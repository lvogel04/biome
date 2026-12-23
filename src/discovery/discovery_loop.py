"""Run discovery on embedded trajectories and their cached descriptor outputs."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from src.discovery.behavior_map import BehaviorMap
from src.discovery.discovery_agent import DiscoveryAgent
from src.discovery.matcher import Matcher
from src.extraction.descriptor import validate_evidence
from src.extraction.vector_store import VectorStore
from src.util.anthropic_client import AnthropicClient
from src.util.schemas import ObservationSchema, Trajectory


class DiscoveryLoop:
    def __init__(self, matcher: Matcher):
        self.matcher = matcher
        self.map = matcher.map

    def pending(self, trajectory: Trajectory, analysis: ObservationSchema):
        if trajectory.target_model != self.map.target_model:
            raise ValueError("Wrong target model")
        validate_evidence(trajectory, analysis)
        rows = self.map.conn.execute(
            """
            SELECT observation_id, observation, decision
            FROM observations JOIN trajectories USING(trajectory_id)
            JOIN embeddings USING(observation_id)
            LEFT JOIN discovery_decisions USING(observation_id)
            WHERE trajectory_id = ? AND audit_id = ? AND target_model = ?
                AND embedding_model = ?
            ORDER BY embedding_id
        """,
            (
                trajectory.trajectory_id,
                trajectory.audit_id,
                trajectory.target_model,
                self.matcher.embedding_model,
            ),
        ).fetchall()
        if [r["observation"] for r in rows] != [
            o.observation for o in analysis.observations
        ]:
            raise ValueError("Descriptor output does not match stored observations")
        return [
            (row["observation_id"], obs)
            for row, obs in zip(rows, analysis.observations, strict=True)
            if row["decision"] is None
        ]

    def process(
        self, trajectory: Trajectory, analysis: ObservationSchema, agent: DiscoveryAgent
    ) -> list[str | None]:
        """Commit each decision separately so interrupted runs can resume."""
        results = []
        for key, obs in self.pending(trajectory, analysis):
            neighborhood = self.matcher.rank(key)
            examples = {m.behavior_id: m.example for m in neighborhood.matches}
            definitions = self.map.definitions()
            # Keep all definitions visible, even those without compatible embeddings.
            ordered = {i: definitions[i] for i in examples} | definitions
            result = agent.discover(
                trajectory,
                obs,
                ordered,
                examples=examples,
                nearby_observations=neighborhood.nearby_observations,
            )
            results.append(self.map.record(key, obs, result))
        return results


def load_analysis(path: Path) -> ObservationSchema:
    cached = json.loads(path.read_text())
    if "behaviors" in cached:
        cached["observations"] = cached.pop("behaviors")
        for item in cached["observations"]:
            item["observation"] = item.pop("behavior")
    return ObservationSchema.model_validate(cached)


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "batch", type=Path, help="Directory containing trajectories.jsonl"
    )
    parser.add_argument(
        "--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2"
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Call the paid discovery model and persist decisions",
    )
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Expected an existing vector store")
    load_dotenv()
    agent = DiscoveryAgent(AnthropicClient()) if args.run else None
    with closing(VectorStore(str(args.database))) as store:
        maps = {}
        for line in (args.batch / "trajectories.jsonl").read_text().splitlines():
            trajectory = Trajectory.model_validate_json(line)
            analysis = load_analysis(args.batch / f"{trajectory.trajectory_id}.json")
            model = trajectory.target_model
            if model not in maps:
                maps[model] = BehaviorMap(store, model)
            matcher = Matcher(maps[model], args.embedding_model)
            loop = DiscoveryLoop(matcher)
            if agent:
                decisions = loop.process(trajectory, analysis, agent)
                print(
                    trajectory.trajectory_id,
                    len(decisions),
                    "processed,",
                    decisions.count(None),
                    "deferred",
                )
            else:
                pending = loop.pending(trajectory, analysis)
                for key, _ in pending:
                    matcher.rank(key)
                print(trajectory.trajectory_id, len(pending), "pending")
        for model, behavior_map in maps.items():
            print(model, len(behavior_map.definitions()), "candidate behaviors")
            for key, definition in behavior_map.definitions().items():
                members = behavior_map.members(key)
                audits = {item["audit_id"] for item in members}
                print(
                    definition.name,
                    len(members),
                    "observations across",
                    len(audits),
                    "audits",
                )
                print("  ", definition.definition)


if __name__ == "__main__":
    main()

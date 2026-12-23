"""Model-specific candidate behaviors and their supporting observations."""

import json
from uuid import uuid4

from src.extraction.vector_store import VectorStore
from src.util.schemas import (
    BehaviorDefinition,
    CreateBehavior,
    DiscoveryDecision,
    MatchBehavior,
    Observation,
)


class BehaviorMap:
    def __init__(self, store: VectorStore, target_model: str):
        self.store = store
        self.target_model = target_model
        self.conn = store.conn
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS behaviors (
                behavior_id TEXT PRIMARY KEY NOT NULL,
                target_model TEXT NOT NULL,
                name TEXT NOT NULL COLLATE NOCASE,
                definition_json TEXT NOT NULL,
                UNIQUE(target_model, name)
            );
            CREATE TABLE IF NOT EXISTS discovery_decisions (
                observation_id TEXT PRIMARY KEY REFERENCES observations ON DELETE CASCADE,
                behavior_id TEXT REFERENCES behaviors,
                decision TEXT NOT NULL CHECK(decision IN ('create','match','defer')),
                rationale TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                CHECK ((decision = 'defer') = (behavior_id IS NULL))
            );
            CREATE INDEX IF NOT EXISTS idx_discovery_behavior
                ON discovery_decisions(behavior_id);
        """)

    def definitions(self) -> dict[str, BehaviorDefinition]:
        return {
            row["behavior_id"]: BehaviorDefinition.model_validate_json(
                row["definition_json"]
            )
            for row in self.conn.execute(
                "SELECT * FROM behaviors WHERE target_model = ? ORDER BY name",
                (self.target_model,),
            )
        }

    def members(self, behavior_id: str) -> list[dict]:
        """Return evidence with audit IDs so sibling branches can be counted together."""
        rows = self.conn.execute(
            """
            SELECT observation_id, observation, trajectory_id, audit_id,
                   decision, rationale, evidence_json
            FROM discovery_decisions JOIN observations USING(observation_id)
            JOIN trajectories USING(trajectory_id)
            WHERE behavior_id = ? AND target_model = ?
        """,
            (behavior_id, self.target_model),
        )
        members = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            members.append(item)
        return members

    def record(
        self, observation_id: str, observation: Observation, result: DiscoveryDecision
    ) -> str | None:
        """Atomically create or join a cluster, or leave the observation unresolved."""
        outcome = result.outcome
        behavior_id = None
        with self.conn:
            source = self.conn.execute(
                """
                SELECT observation FROM observations JOIN trajectories USING(trajectory_id)
                WHERE observation_id = ? AND target_model = ?
            """,
                (observation_id, self.target_model),
            ).fetchone()
            if not source or source["observation"] != observation.observation:
                raise ValueError("Observation does not belong to this map")
            if isinstance(outcome, CreateBehavior):
                definition = outcome.proposed_behavior
                behavior_id = str(uuid4())
                self.conn.execute(
                    """
                    INSERT INTO behaviors(behavior_id,target_model,name,definition_json)
                    VALUES (?,?,?,?)
                """,
                    (
                        behavior_id,
                        self.target_model,
                        definition.name.strip(),
                        definition.model_dump_json(),
                    ),
                )
            elif isinstance(outcome, MatchBehavior):
                behavior_id = outcome.behavior_id
                if behavior_id not in self.definitions():
                    raise ValueError("Behavior does not belong to this map")
            self.conn.execute(
                """
                INSERT INTO discovery_decisions
                    (observation_id,behavior_id,decision,rationale,evidence_json)
                VALUES (?,?,?,?,?)
            """,
                (
                    observation_id,
                    behavior_id,
                    outcome.decision,
                    result.rationale,
                    json.dumps(observation.model_dump()["evidence"]),
                ),
            )
        return behavior_id

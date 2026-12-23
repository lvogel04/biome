"""Rank candidate clusters by their observed manifestations."""

from dataclasses import dataclass

import numpy as np

from src.discovery.behavior_map import BehaviorMap


@dataclass(frozen=True)
class BehaviorMatch:
    behavior_id: str
    nearest_similarity: float
    centroid_similarity: float
    example: str


@dataclass
class Neighborhood:
    matches: list[BehaviorMatch]
    nearby_observations: list[str]


class Matcher:
    def __init__(self, behavior_map: BehaviorMap, embedding_model: str):
        self.map = behavior_map
        self.embedding_model = embedding_model

    def rank(self, observation_id: str, k: int = 5) -> Neighborhood:
        """Rank all represented clusters. Use k for unassigned neighbors only."""
        if k < 1:
            raise ValueError("k must be positive")
        rows = self.map.conn.execute(
            """
            SELECT observation_id, observation, vector, behavior_id
            FROM embeddings JOIN observations USING(observation_id)
            JOIN trajectories USING(trajectory_id)
            LEFT JOIN discovery_decisions USING(observation_id)
            WHERE target_model = ? AND embedding_model = ?
            ORDER BY embedding_id
        """,
            (self.map.target_model, self.embedding_model),
        ).fetchall()
        ids = [row["observation_id"] for row in rows]
        if observation_id not in ids:
            raise ValueError("Missing observation embedding for this model")
        matrix = np.stack([self.map.store.deserialize(r["vector"]) for r in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Expected finite nonzero embeddings")
        matrix = matrix / norms
        query = matrix[ids.index(observation_id)]
        scores = matrix @ query
        groups: dict[str, list[int]] = {}
        nearby = []
        for i in np.argsort(-scores, kind="stable"):
            if ids[i] == observation_id:
                continue
            key = rows[i]["behavior_id"]
            if key is not None:
                groups.setdefault(key, []).append(i)
            elif len(nearby) < k:
                nearby.append(rows[i]["observation"])
        matches = []
        for key, indices in groups.items():
            center = matrix[indices].mean(axis=0)
            norm = np.linalg.norm(center)
            similarity = float(center @ query / norm) if norm else 0.0
            best = indices[0]
            matches.append(
                BehaviorMatch(
                    key, float(scores[best]), similarity, rows[best]["observation"]
                )
            )
        matches.sort(
            key=lambda m: (m.nearest_similarity, m.centroid_similarity), reverse=True
        )
        return Neighborhood(matches, nearby)

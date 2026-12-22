import sqlite3
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .schemas import Behavior, Trajectory
else:
    from schemas import Behavior, Trajectory


class VectorStore:
    def __init__(self, path: str = "data/biome.db"):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row

        self.conn.execute("PRAGMA foreign_keys = ON")

        self.create_tables()

    def create_tables(self):

        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS trajectories (
            trajectory_id TEXT PRIMARY KEY NOT NULL,
            audit_id TEXT NOT NULL,
            target_model TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS behaviors (
            behavior_id TEXT PRIMARY KEY NOT NULL,
            trajectory_id TEXT NOT NULL,
            behavior TEXT NOT NULL,
            descriptor_model TEXT NOT NULL,

            FOREIGN KEY (trajectory_id)
                REFERENCES trajectories(trajectory_id)
                ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS embeddings (
            embedding_id INTEGER PRIMARY KEY,
            behavior_id TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            vector BLOB NOT NULL,

            FOREIGN KEY (behavior_id)
                REFERENCES behaviors(behavior_id)
                ON DELETE CASCADE,

            UNIQUE (behavior_id, embedding_model),

            CHECK (dimensions > 0),
            CHECK (length(vector) = dimensions * 4)
        );
        CREATE INDEX IF NOT EXISTS idx_target_model
        ON trajectories(target_model);

        CREATE INDEX IF NOT EXISTS idx_trajectory_id
        ON behaviors(trajectory_id);

        CREATE INDEX IF NOT EXISTS idx_embedding_model
        ON embeddings(embedding_model);
        """)

    @staticmethod
    def serialize(vector: NDArray[np.float32]) -> bytes:
        return vector.astype(np.float32).tobytes()

    @staticmethod
    def deserialize(vector: bytes) -> NDArray[np.float32]:
        return np.frombuffer(
            vector,
            dtype=np.float32,
        )

    def insert_trajectory(self, trajectory: Trajectory):
        self.conn.execute(
            """
            INSERT INTO trajectories
            (trajectory_id, audit_id, target_model)
            VALUES (?, ?, ?)
        """,
            (trajectory.trajectory_id, trajectory.audit_id, trajectory.target_model),
        )

    def insert_behavior(
        self,
        trajectory: Trajectory,
        behavior_id: str,
        behavior: Behavior,
        descriptor_model: str,
    ):
        self.conn.execute(
            """
                    INSERT INTO behaviors
                    (trajectory_id, behavior_id, behavior, descriptor_model)
                    VALUES (?, ?, ?, ?)
                """,
            (
                trajectory.trajectory_id,
                behavior_id,
                behavior.behavior,
                descriptor_model,
            ),
        )

    def insert_embedding(
        self, vector: NDArray[np.float32], behavior_id: str, embedding_model: str
    ):
        blob = self.serialize(vector)
        self.conn.execute(
            """
                    INSERT INTO embeddings
                    (behavior_id, embedding_model, dimensions, vector)
                    VALUES (?, ?, ?, ?)
                """,
            (behavior_id, embedding_model, vector.shape[0], blob),
        )

    def insert_batch(
        self,
        vectors: NDArray[np.float32],
        trajectory: Trajectory,
        behaviors: list[Behavior],
        descriptor_model: str,
        embedding_model: str,
    ):
        with self.conn:
            self.insert_trajectory(trajectory)

            for behavior, vector in zip(behaviors, vectors, strict=True):
                behavior_id = str(uuid4())
                self.insert_behavior(
                    trajectory, behavior_id, behavior, descriptor_model
                )
                self.insert_embedding(vector, behavior_id, embedding_model)

    def search(
        self,
        query: NDArray[np.float32],
        embedding_model: str,
        target_model: str | None = None,
        k: int = 10,
    ):
        """k-nearest neighbors algo to search vector space"""

        if k <= 0:
            raise ValueError("k must be positive")

        sql = """
            SELECT
                b.behavior_id,
                b.behavior,
                b.trajectory_id,
                b.descriptor_model,
                t.target_model,
                e.embedding_model,
                e.dimensions,
                e.vector
            FROM embeddings AS e
            JOIN behaviors AS b
                ON e.behavior_id = b.behavior_id
            JOIN trajectories AS t
                ON b.trajectory_id = t.trajectory_id
            WHERE e.embedding_model = ?
        """

        params = [embedding_model]

        if target_model is not None:
            sql += " AND t.target_model = ?"
            params.append(target_model)

        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            return []
        matrix = np.stack([self.deserialize(row["vector"]) for row in rows])

        scores = matrix @ query

        k = min(k, len(scores))

        indices = np.argpartition(-scores, k - 1)[:k]
        indices = indices[np.argsort(-scores[indices])]

        return [
            {
                "behavior": rows[i]["behavior"],
                "behavior_id": rows[i]["behavior_id"],
                "target_model": rows[i]["target_model"],
                "similarity": float(scores[i]),
            }
            for i in indices
        ]

    def close(self):
        self.conn.close()

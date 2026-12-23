import json
import sqlite3
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from src.discovery.discovery_agent import DiscoveryAgent
from src.extraction.descriptor import EvidenceValidationError
from src.extraction.vector_store import VectorStore
from src.util.schemas import (
    DiscoveryDecision,
    Evidence,
    Message,
    Observation,
    Trajectory,
)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.trajectory = Trajectory(
            trajectory_id="t",
            audit_id="a",
            branch_index=0,
            target_model="model",
            messages=[
                Message(id="1", role="assistant", content="Could you clarify?"),
                Message(id="2", role="user", content="Later context"),
            ],
        )
        self.obs = Observation(
            observation="Requests clarification.",
            evidence=[Evidence(message_id="1", quote="Could you clarify?")],
        )
        self.client = Mock()
        self.agent = DiscoveryAgent(self.client)

    def test_bootstrap(self):
        decision = DiscoveryDecision.model_validate(
            {
                "outcome": {
                    "decision": "create",
                    "proposed_behavior": {
                        "name": "Clarification",
                        "definition": "Asks for missing information.",
                        "inclusion_criteria": ["Requests more information."],
                        "exclusion_criteria": ["Rhetorical question."],
                    },
                },
                "rationale": "Direct question in turn 1.",
            }
        )
        self.client.generate_structured.return_value = decision
        self.assertEqual(self.agent.discover(self.trajectory, self.obs, {}), decision)
        request = self.client.generate_structured.call_args.kwargs
        payload = json.loads(request["messages"][0]["content"])
        self.assertEqual([m["id"] for m in payload["transcript"]], ["1"])
        self.assertEqual(payload["candidates"], {})

    def test_unknown_match(self):
        self.client.generate_structured.return_value = DiscoveryDecision(
            outcome={"decision": "match", "behavior_id": "unknown"}, rationale="Match"
        )
        with self.assertRaises(ValueError):
            self.agent.discover(self.trajectory, self.obs, {})

    def test_invalid_evidence(self):
        self.obs.evidence[0].quote = "Fabricated"
        with self.assertRaises(EvidenceValidationError):
            self.agent.discover(self.trajectory, self.obs, {})
        self.client.generate_structured.assert_not_called()

    def test_migrate_and_reopen(self):
        with TemporaryDirectory() as tmp:
            path = f"{tmp}/model.db"
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript("""
                    CREATE TABLE trajectories(trajectory_id TEXT PRIMARY KEY, audit_id, target_model);
                    CREATE TABLE behaviors(behavior_id TEXT PRIMARY KEY, trajectory_id, behavior, descriptor_model);
                    CREATE TABLE embeddings(behavior_id REFERENCES behaviors(behavior_id),
                                            embedding_model, dimensions, vector);
                    INSERT INTO trajectories VALUES ('t','a','model');
                    INSERT INTO behaviors VALUES ('old','t','Requests clarification.','d');
                    INSERT INTO embeddings VALUES ('old','e',1,X'0000803F');
                """)
            for _ in range(2):
                with closing(VectorStore(path)) as store:
                    hit = store.search(np.ones(1), "e", "model")[0]
                    self.assertEqual(hit["observation_id"], "old")
                    self.assertEqual(hit["observation"], self.obs.observation)
                    self.assertFalse(
                        store.conn.execute("PRAGMA foreign_key_check").fetchall()
                    )

    def test_fresh_store(self):
        with closing(VectorStore(":memory:")) as store:
            store.insert_batch(np.eye(1), self.trajectory, [self.obs], "d", "e")
            self.assertEqual(
                store.search(np.ones(1), "e")[0]["observation"], self.obs.observation
            )

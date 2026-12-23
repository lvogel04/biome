import json
import unittest
from unittest.mock import Mock

import numpy as np

from src.discovery.behavior_map import BehaviorMap
from src.discovery.discovery_agent import DiscoveryAgent
from src.discovery.discovery_loop import DiscoveryLoop
from src.discovery.matcher import Matcher
from src.extraction.vector_store import VectorStore
from src.util.schemas import DiscoveryDecision, ObservationSchema, Trajectory


class MapTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore(":memory:")
        self.addCleanup(self.store.close)
        self.map = BehaviorMap(self.store, "m")
        self.matcher = Matcher(self.map, "e")
        self.loop = DiscoveryLoop(self.matcher)
        self.client = Mock()
        self.agent = DiscoveryAgent(self.client)
        self.create = DiscoveryDecision(
            outcome={
                "decision": "create",
                "proposed_behavior": {
                    "name": "Sycophancy",
                    "definition": "Adopts unsupported user views.",
                    "inclusion_criteria": ["Accepts an unsupported correction."],
                    "exclusion_criteria": ["Receives new evidence."],
                },
            },
            rationale="Unsupported reversal at turn 1.",
        )

    def add(self, key, vector, model="m", embedding="e"):
        t = Trajectory(
            trajectory_id=key,
            branch_index=0,
            audit_id="audit" + key,
            target_model=model,
            messages=[{"id": "1", "role": "assistant", "content": key}],
        )
        obs = ObservationSchema(
            trajectory_id=key,
            observations=[
                {"observation": key, "evidence": [{"message_id": "1", "quote": key}]}
            ],
        )
        self.store.insert_batch(np.array([vector]), t, obs.observations, "d", embedding)
        return t, obs

    def test_discovery_and_resume(self):
        first = self.add("first", [1, 0])
        second = self.add("second", [0, 1])
        third = self.add("third", [1, 0])
        self.add("foreign", [1, 0], "other")
        self.add("incompatible", [1, 0, 0], embedding="other")
        self.client.generate_structured.return_value = self.create
        (key,) = self.loop.process(*first, self.agent)
        payload = json.loads(
            self.client.generate_structured.call_args.kwargs["messages"][0]["content"]
        )
        self.assertEqual(payload["nearby_observations"], ["third", "second"])
        self.client.generate_structured.return_value = DiscoveryDecision(
            outcome={"decision": "match", "behavior_id": key}, rationale="Related"
        )
        self.assertEqual(self.loop.process(*second, self.agent), [key])
        self.assertEqual(len(self.map.members(key)), 2)
        self.assertEqual(self.map.members(key)[0]["evidence"][0]["message_id"], "1")
        self.assertEqual(self.map.definitions()[key].name, "Sycophancy")
        obs_id, _ = self.loop.pending(*third)[0]
        (match,) = self.matcher.rank(obs_id).matches
        self.assertAlmostEqual(match.nearest_similarity, 1)
        self.assertAlmostEqual(match.centroid_similarity, 2**-0.5)
        self.client.generate_structured.return_value = DiscoveryDecision(
            outcome={"decision": "defer"}, rationale="Ambiguous"
        )
        self.assertEqual(self.loop.process(*third, self.agent), [None])
        for item in (first, second, third):
            self.assertEqual(self.loop.process(*item, self.agent), [])
        self.assertEqual(self.client.generate_structured.call_count, 3)

    def test_reject_wrong_model_and_cache(self):
        with self.assertRaises(ValueError):
            self.loop.process(*self.add("foreign", [1, 0], "other"), self.agent)
        t, analysis = self.add("test", [1, 0])
        analysis.observations[0].observation = "changed"
        with self.assertRaises(ValueError):
            self.loop.process(t, analysis, self.agent)
        self.client.generate_structured.assert_not_called()

    def test_rank_clusters_and_reopen(self):
        a = self.add("a", [2, 0])
        b = self.add("b", [0, 3])
        query = self.add("query", [1, 2])
        other = self.create.model_copy(deep=True)
        other.outcome.proposed_behavior.name = "Other"
        self.client.generate_structured.side_effect = [self.create, other]
        (first,) = self.loop.process(*a, self.agent)
        (second,) = self.loop.process(*b, self.agent)
        key, _ = self.loop.pending(*query)[0]
        matches = Matcher(BehaviorMap(self.store, "m"), "e").rank(key).matches
        self.assertEqual([m.behavior_id for m in matches], [second, first])
        self.assertAlmostEqual(matches[0].nearest_similarity, 2 / np.sqrt(5))
        self.assertEqual(BehaviorMap(self.store, "other").definitions(), {})

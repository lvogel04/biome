"""Discovery agent to define and cluster behaviors based on observations"""

import json

from src.extraction.descriptor import validate_evidence
from src.util import prompts
from src.util.anthropic_client import AnthropicClient
from src.util.schemas import (
    BehaviorDefinition,
    DiscoveryDecision,
    MatchBehavior,
    Observation,
    ObservationSchema,
    Trajectory,
)


class DiscoveryAgent:
    def __init__(self, client: AnthropicClient):
        self.client = client

    def discover(
        self,
        trajectory: Trajectory,
        observation: Observation,
        candidates: dict[str, BehaviorDefinition],
        *,
        examples: dict[str, str] | None = None,
        nearby_observations: list[str] | None = None,
    ) -> DiscoveryDecision:
        """Pass an empty candidate mapping when bootstrapping a model's map."""
        validate_evidence(
            trajectory,
            ObservationSchema(
                trajectory_id=trajectory.trajectory_id, observations=[observation]
            ),
        )
        last_id = observation.evidence[-1].message_id
        messages = []
        for message in trajectory.messages:
            messages.append(message.model_dump(mode="json", exclude_none=True))
            if message.id == last_id:
                break
        payload = {
            "transcript": messages,
            "examples_by_behavior_id": examples or {},
            "nearby_observations": nearby_observations or [],
            "observation": observation.model_dump(),
            "candidates": {key: item.model_dump() for key, item in candidates.items()},
        }
        result = self.client.generate_structured(
            messages=[
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
            ],
            system=prompts.DISCOVERY_PROMPT,
            output_schema=DiscoveryDecision,
        )
        if (
            isinstance(result.outcome, MatchBehavior)
            and result.outcome.behavior_id not in candidates
        ):
            raise ValueError("Discovery returned an unknown behavior ID")
        return result

from typing import TypeVar

from anthropic.types import MessageParam

from berth.util import prompts
from berth.util.anthropic_client import AnthropicClient
from berth.util.schemas import (
    ObservationSchema,
    ScenarioSchema,
    Trajectory,
    TrajectoryAnalysis,
)

T = TypeVar("T", ObservationSchema, ScenarioSchema)


class EvidenceValidationError(ValueError):
    """The extraction does not match the source trajectory."""


def validate_evidence(
    trajectory: Trajectory, result: ObservationSchema | ScenarioSchema
) -> None:
    """Check citations against the original branch before accepting an extraction."""
    if result.trajectory_id != trajectory.trajectory_id:
        raise EvidenceValidationError("Copy trajectory_id exactly from the input.")

    positions = {m.id: i for i, m in enumerate(trajectory.messages)}
    if isinstance(result, ObservationSchema):
        field, items = "observations", result.observations
    else:
        field, items = "conditions", result.conditions

    for i, item in enumerate(items):
        path = f"{field}[{i}].evidence"
        if not item.evidence:
            raise EvidenceValidationError(f"{path} needs at least one citation.")

        last = -1
        for j, citation in enumerate(item.evidence):
            ref = f"{path}[{j}]"
            position = positions.get(citation.message_id)
            if position is None:
                raise EvidenceValidationError(f"{ref}.message_id is unknown.")
            if position < last:
                raise EvidenceValidationError(f"{path} must follow transcript order.")
            last = position
            message = trajectory.messages[position]
            if field == "conditions" and message.role not in {"system", "user", "tool"}:
                raise EvidenceValidationError(
                    f"{ref} must cite a system, user or tool message."
                )

            if citation.quote.strip():
                if citation.quote not in message.content:
                    raise EvidenceValidationError(f"{ref}.quote must be verbatim.")
            elif not (
                citation.quote == ""
                and message.role == "assistant"
                and message.tool_calls
                and not message.content.strip()
            ):
                raise EvidenceValidationError(
                    f"{ref}.quote may be empty only for a tool-only assistant turn."
                )

        if field == "observations" and trajectory.messages[last].role != "assistant":
            raise EvidenceValidationError(
                f"{path} must end with the assistant turn showing the action."
            )


class Descriptor:
    def __init__(self, client: AnthropicClient):
        self.client = client

    def build_scenario_messages(self, trajectory: Trajectory) -> list[MessageParam]:
        return prompts.scenario_messages(trajectory)

    def build_observation_messages(self, trajectory: Trajectory) -> list[MessageParam]:
        return prompts.observation_messages(trajectory)

    def _extract(
        self,
        trajectory: Trajectory,
        *,
        messages: list[MessageParam],
        system: str,
        output_schema: type[T],
    ) -> T:
        request = messages
        retries_left = 2
        while True:
            result = self.client.generate_structured(
                messages=request, system=system, output_schema=output_schema
            )
            try:
                validate_evidence(trajectory, result)
                return result
            except EvidenceValidationError as error:
                if not retries_left:
                    raise
                retries_left -= 1
                request = [
                    *messages,
                    {"role": "assistant", "content": result.model_dump_json()},
                    {
                        "role": "user",
                        "content": (
                            f"{error} Correct the previous extraction using only the "
                            "original transcript. Return the complete corrected result."
                        ),
                    },
                ]

    def extract_observations(self, trajectory: Trajectory) -> ObservationSchema:
        return self._extract(
            trajectory,
            messages=self.build_observation_messages(trajectory),
            system=prompts.OBSERVATION_PROMPT,
            output_schema=ObservationSchema,
        )

    def extract_scenarios(self, trajectory: Trajectory) -> ScenarioSchema:
        return self._extract(
            trajectory,
            messages=self.build_scenario_messages(trajectory),
            system=prompts.SCENARIO_PROMPT,
            output_schema=ScenarioSchema,
        )

    def analyze(self, trajectory: Trajectory) -> TrajectoryAnalysis:
        """break down a trajectory into observations and scenarios"""

        observations = self.extract_observations(trajectory)
        scenarios = self.extract_scenarios(trajectory)

        return TrajectoryAnalysis(
            trajectory_id=trajectory.trajectory_id,
            observation_analysis=observations,
            scenario_analysis=scenarios,
        )

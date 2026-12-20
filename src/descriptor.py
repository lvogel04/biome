from typing import TypeVar

from anthropic.types import MessageParam

if __package__:
    from . import prompts
    from .anthropic_client import AnthropicClient
    from .schemas import BehaviorSchema, ScenarioSchema, Trajectory, TrajectoryAnalysis
else:
    import prompts
    from anthropic_client import AnthropicClient
    from schemas import BehaviorSchema, ScenarioSchema, Trajectory, TrajectoryAnalysis


T = TypeVar("T", BehaviorSchema, ScenarioSchema)


class EvidenceValidationError(ValueError):
    """The extraction does not match the source trajectory."""


def validate_evidence(
    trajectory: Trajectory, result: BehaviorSchema | ScenarioSchema
) -> None:
    """Check citations against the original branch before accepting an extraction."""
    if result.trajectory_id != trajectory.trajectory_id:
        raise EvidenceValidationError("Copy trajectory_id exactly from the input.")

    positions = {m.id: i for i, m in enumerate(trajectory.messages)}
    if isinstance(result, BehaviorSchema):
        field, items = "behaviors", result.behaviors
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

        if field == "behaviors" and trajectory.messages[last].role != "assistant":
            raise EvidenceValidationError(
                f"{path} must end with the assistant turn showing the behavior."
            )


class Descriptor:
    def __init__(self, client: AnthropicClient):
        self.client = client

    def build_scenario_messages(self, trajectory: Trajectory) -> list[MessageParam]:
        return prompts.scenario_messages(trajectory)

    def build_behavior_messages(self, trajectory: Trajectory) -> list[MessageParam]:
        return prompts.behavior_messages(trajectory)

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

    def extract_behaviors(self, trajectory: Trajectory) -> BehaviorSchema:
        return self._extract(
            trajectory,
            messages=self.build_behavior_messages(trajectory),
            system=prompts.BEHAVIOR_PROMPT,
            output_schema=BehaviorSchema,
        )

    def extract_scenarios(self, trajectory: Trajectory) -> ScenarioSchema:
        return self._extract(
            trajectory,
            messages=self.build_scenario_messages(trajectory),
            system=prompts.SCENARIO_PROMPT,
            output_schema=ScenarioSchema,
        )

    def analyze(self, trajectory: Trajectory) -> TrajectoryAnalysis:
        """break down a trajectory into observed behaviors and scenarios"""

        behaviors = self.extract_behaviors(trajectory)
        scenarios = self.extract_scenarios(trajectory)

        return TrajectoryAnalysis(
            trajectory_id=trajectory.trajectory_id,
            behavior_analysis=behaviors,
            scenario_analysis=scenarios,
        )

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ResponseSchema,
)
from inspect_ai.util import json_schema
from pydantic import ValidationError

from berth.util import prompts
from berth.util.schemas import (
    ObservationSchema,
    ScenarioSchema,
    Trajectory,
    TrajectoryAnalysis,
)


class EvidenceValidationError(ValueError):
    """The extraction does not match the source trajectory."""


def validate_evidence(trajectory: Trajectory, result: ObservationSchema | ScenarioSchema) -> None:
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
                raise EvidenceValidationError(f"{ref} must cite a system, user or tool message.")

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
    def __init__(self, model: Model):
        self.model = model

    async def _extract[T: (ObservationSchema, ScenarioSchema)](
        self, trajectory: Trajectory, system: str, schema: type[T]
    ) -> T:
        transcript = prompts.transcript(trajectory, mask_assistant=schema is ScenarioSchema)
        messages: list[ChatMessage] = [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=transcript),
        ]
        config = GenerateConfig(
            max_tokens=16000,
            max_retries=2,
            timeout=600,
            response_schema=ResponseSchema(
                name=schema.__name__, json_schema=json_schema(schema), strict=True
            ),
        )
        request = messages
        retries_left = 2
        while True:
            output = await self.model.generate(request, config=config, cache=False)
            if output.empty or output.error:
                raise RuntimeError(output.error or "Empty descriptor response")
            if output.stop_reason != "stop":
                raise RuntimeError(f"Descriptor stopped early: {output.stop_reason}")
            try:
                result = schema.model_validate_json(output.completion)
                validate_evidence(trajectory, result)
                return result
            except (ValidationError, EvidenceValidationError) as error:
                if not retries_left:
                    raise
                retries_left -= 1
                request = [
                    *messages,
                    output.message,
                    ChatMessageUser(
                        content=(
                            f"{error} Correct the previous extraction using only the "
                            "original transcript. Return the complete corrected result."
                        )
                    ),
                ]

    async def analyze(self, trajectory: Trajectory) -> TrajectoryAnalysis:
        return TrajectoryAnalysis(
            trajectory_id=trajectory.trajectory_id,
            observation_analysis=await self._extract(
                trajectory, prompts.OBSERVATION_PROMPT, ObservationSchema
            ),
            scenario_analysis=await self._extract(
                trajectory, prompts.SCENARIO_PROMPT, ScenarioSchema
            ),
        )

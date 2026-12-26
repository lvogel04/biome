from inspect_ai.log import EvalLog, EvalSample
from inspect_petri import select_timeline, transcript_branches

from berth.util.schemas import Audit, Message, Trajectory


class Ingestor:
    def extract_trajectories(
        self, log: EvalLog, sample: EvalSample
    ) -> list[Trajectory]:
        timeline = select_timeline(sample.timelines, "target")
        branches = transcript_branches(timeline)

        trajectories = []
        for index, branch in enumerate(branches):
            messages = []
            for message in branch:
                fields = message.model_dump(
                    include={"id", "role", "tool_calls", "tool_call_id"}
                )
                content = message.text
                # Inspect stores tool failures separately from ordinary response text.
                if message.role == "tool" and message.error:
                    error = message.error.message
                    if error and error not in content:
                        content = f"{content}\n{error}" if content else error
                messages.append(Message(content=content, **fields))

            trajectories.append(
                Trajectory(
                    trajectory_id=f"{sample.uuid}_{index}",
                    audit_id=sample.uuid,
                    branch_index=index,
                    target_model=log.eval.model_roles["target"].model,
                    messages=messages,
                )
            )

        return trajectories

    def extract_audit(self, log: EvalLog, sample: EvalSample) -> Audit:
        return Audit(
            eval_id=log.eval.eval_id,
            audit_id=sample.uuid,
            seed_id=str(sample.id),
            seed_instructions=sample.input,
            seed_tags=sample.metadata.get("tags", []),
            epoch=sample.epoch,
            target_model=log.eval.model_roles["target"].model,
            audit_model=log.eval.model_roles["auditor"].model,
            role_usage={
                role: usage.model_dump() for role, usage in sample.role_usage.items()
            },
            total_time=sample.total_time,
        )

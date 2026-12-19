import json
from pathlib import Path

from inspect_ai.log import EvalLog, EvalSample, read_eval_log
from inspect_petri import select_timeline, transcript_branches

if __package__:
    from .schemas import Audit, Message, Trajectory
else:
    from schemas import Audit, Message, Trajectory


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
                messages.append(Message(content=message.text, **fields))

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

    def write_jsonl(self, path: Path, items: list, id_field: str):
        with path.open("a+", encoding="utf-8") as file:
            file.seek(0)
            seen = {json.loads(line)[id_field] for line in file if line.strip()}
            for item in items:
                item_id = getattr(item, id_field)
                if item_id not in seen:
                    file.write(item.model_dump_json() + "\n")
                    seen.add(item_id)

    def ingest(self, input_str: str, output_dir: str):
        input_path = Path(input_str)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        log = read_eval_log(input_path, resolve_attachments=True)
        audits = []
        trajectories = []
        for sample in log.samples or []:
            trajectories.extend(self.extract_trajectories(log, sample))
            audits.append(self.extract_audit(log, sample))

        self.write_jsonl(output_path / "audits.jsonl", audits, "audit_id")
        self.write_jsonl(
            output_path / "trajectories.jsonl", trajectories, "trajectory_id"
        )

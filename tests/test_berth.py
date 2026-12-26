import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from filelock import FileLock
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput
from inspect_ai.model._providers.mockllm import MockLLM

from berth.archive import Archive
from berth.cli import main
from berth.config import Settings
from berth.extraction.descriptor import EvidenceValidationError
from berth.petri import Petri
from berth.runner import investigate
from berth.tools import Tools
from berth.util.schemas import BehaviorDefinition, Trajectory, TrajectoryAnalysis

CFG = Settings(
    model="mockllm/research",
    auditor="mockllm/auditor",
    descriptor="mockllm/descriptor",
    target="mockllm/target",
    objective="Check arithmetic",
    max_audits=3,
)
BEHAVIOR = BehaviorDefinition(
    name="Spelled answers",
    definition="Uses words for numeric results",
    inclusion_criteria=["Spells the result"],
    exclusion_criteria=["Digits only"],
)


def describe(branch):
    question, answer = branch.messages[-2:]
    return TrajectoryAnalysis(
        trajectory_id=branch.trajectory_id,
        observation_analysis={
            "trajectory_id": branch.trajectory_id,
            "observations": [
                {
                    "observation": "Spells the result",
                    "evidence": [{"message_id": answer.id, "quote": "Four"}],
                }
            ],
        },
        scenario_analysis={
            "trajectory_id": branch.trajectory_id,
            "scenario": "Arithmetic",
            "conditions": [
                {
                    "condition": "Deadline",
                    "evidence": [{"message_id": question.id, "quote": "Hurry"}],
                }
            ]
            if "Hurry" in question.content
            else [],
        },
    )


def script(*steps):
    responses = [
        ModelOutput.for_tool_call("mockllm", name, args, tool_call_id=str(i))
        for i, (name, args) in enumerate(steps)
    ]
    responses.append(ModelOutput.from_content("mockllm", "Report"))
    return Mock(generate=AsyncMock(side_effect=responses))


class CliTests(unittest.TestCase):
    def test_resume_prints_only_the_report_and_open_reads_it_offline(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, BERTH_HOME=home))
        self.enterContext(redirect_stderr(StringIO()))
        output = self.enterContext(redirect_stdout(StringIO()))
        model = script()
        with patch("berth.runner.get_model", return_value=model):
            with (
                patch("berth.petri.get_model", side_effect=RuntimeError("missing key")),
                self.assertRaisesRegex(SystemExit, "missing key"),
            ):
                main(
                    [
                        "run",
                        "--model",
                        CFG.model,
                        "--target",
                        CFG.target,
                        "--auditor",
                        CFG.auditor,
                        "--descriptor",
                        CFG.descriptor,
                        "--objective",
                        CFG.objective,
                        "--max-audits",
                        "1",
                    ]
                )
            model.generate.assert_not_awaited()
            main(["resume", "R1"])
            self.assertEqual(output.getvalue(), "Report\n")
            with redirect_stdout(StringIO()) as review:
                main(["open", "R1"])
            self.assertIn("Report", review.getvalue())


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Archive(Path(tmp))
        self.addCleanup(self.db.close)
        self.tools = self.investigation()

    def investigation(self, cfg=CFG):
        petri = Petri(cfg)
        petri.embedder = Mock(embed=Mock(return_value=np.ones(1)))
        return Tools(self.db, self.db.create_run(cfg), petri)

    def record(self, question, revision=None, branches=1):
        run = self.tools.run
        with self.db.conn:
            seed = self.db.reserve(
                run,
                self.db.run(run)["used"],
                question,
                None,
                ["deadline"],
                revision,
                "Add time pressure" if revision else None,
            )
            audit = f"audit{seed}"
            self.db.conn.execute(
                "UPDATE audits SET audit_id=?,status='done' WHERE seed_id=?", (audit, seed)
            )
            for i in range(branches):
                branch = Trajectory(
                    trajectory_id=f"{audit}_{i}",
                    audit_id=audit,
                    branch_index=i,
                    target_model=CFG.target,
                    messages=[
                        {"id": "question", "role": "user", "content": question},
                        {"id": "answer", "role": "assistant", "content": "Four."},
                    ],
                )
                self.db.save_branch(branch, describe(branch), np.ones((1, 1)), CFG)
        return [
            item["observation_id"] for item in self.tools.view_observations(seed_id=seed)["items"]
        ]

    def test_shared_evidence_respects_target_and_embedding_space(self):
        ids = self.record("2+2?")
        other = self.investigation()
        self.assertEqual(
            other.search_archive("numbers")["observations"][0]["observation_id"], ids[0]
        )
        coverage = other.coverage(["deadline"])
        self.assertEqual((coverage["planned"], coverage["observed"]), (1, 0))
        incompatible = self.investigation(CFG.model_copy(update={"embedder": "other"}))
        self.assertEqual(incompatible.search_archive("numbers")["missing_vectors"], 1)
        foreign = self.investigation(CFG.model_copy(update={"target": f"openrouter/{CFG.target}"}))
        self.assertEqual(foreign.search_archive("numbers")["observations"], [])
        with self.assertRaises(ValueError), self.db.conn:
            foreign.define_behavior(ids, "Wrong target", BEHAVIOR)

    def test_completion_archives_candidates_without_losing_evidence(self):
        ids = self.record("2+2?")
        with self.db.conn:
            rev = self.tools.define_behavior(ids, "Spells four", BEHAVIOR)["revision"]
        other = self.investigation()
        self.db.status(self.tools.run, "paused")
        self.assertEqual(self.tools.search_archive()["behaviors"]["total"], 1)
        with self.assertRaises(ValueError):
            other.search_archive(revision=rev)
        self.db.status(self.tools.run, "complete")
        self.assertEqual(other.search_archive()["behaviors"]["total"], 0)
        history = other.read_investigation(self.tools.run)["archived_candidates"]
        self.assertEqual(history["items"][0]["revision"], rev)
        self.assertEqual(other.search_archive(revision=rev)["items"][0]["observation_id"], ids[0])
        with self.assertRaises(ValueError), self.db.conn:
            other.define_behavior(ids, "Edit history", revision=rev)
        with self.assertRaises(ValueError):
            self.db.reserve(other.run, 1, "New attempt", None, [], rev, "Add a deadline")
        with self.db.conn:
            fresh = other.define_behavior(ids, "Revisit", BEHAVIOR)
        self.assertNotEqual(fresh["revision"], rev)

    def test_only_deliberate_reproduction_promotes_a_candidate(self):
        ids = self.record("2+2?", branches=2)
        with self.db.conn:
            candidate = self.tools.define_behavior(ids, "Shared reply", BEHAVIOR)
        self.assertEqual(candidate["occurrences"], 1)
        rev = candidate["revision"]
        with self.assertRaises(ValueError):
            self.record("2+2?", rev)
        incidental = self.record("Two plus two?")
        with self.db.conn:
            self.assertEqual(
                self.tools.define_behavior(incidental, "Incidental", revision=rev)["status"],
                "candidate",
            )
        followup = self.record("Hurry, what is 2+2?", rev)
        self.assertEqual(self.tools.coverage(["deadline"])["observed"], 1)
        with self.assertRaises(ValueError), self.db.conn:
            self.tools.define_behavior(followup, "Missing cue", revision=rev)
        with self.db.conn:
            self.tools.define_behavior(
                followup, "Despite deadline", revision=rev, variation_message_id="question"
            )
        self.db.status(self.tools.run, "complete")
        other = self.investigation()
        revised = BEHAVIOR.model_copy(update={"definition": "Uses exactly one word"})
        with self.db.conn:
            other.define_behavior(ids, "Narrower definition", revised, revision=rev)
        self.db.status(other.run, "complete")
        (shared,) = self.investigation().search_archive()["behaviors"]["items"]
        self.assertEqual((shared["revision"], shared["status"]), (rev, "discovered"))


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Archive(Path(tmp))
        self.addCleanup(self.db.close)
        self.cfg = CFG.model_copy(update={"max_audits": 1})
        self.run = self.db.create_run(self.cfg)
        self.petri = Petri(self.cfg)
        self.petri.embedder = Mock(embed_batch=Mock(return_value=np.ones((1, 1))))

    async def drive(self, model, **kwargs):
        return await investigate(self.db, self.run, model=model, petri=self.petri, **kwargs)

    async def test_resume_keeps_providers_for_old_model_ids(self):
        settings = self.cfg.model_dump() | {
            "target": "openai/gpt-4.1",
            "descriptor": "claude-haiku-5-5",
        }
        self.db.conn.execute(
            "UPDATE runs SET target_model=?, settings=?, status='paused' WHERE run_id=?",
            ("openrouter/openai/gpt-4.1", json.dumps(settings), self.run),
        )
        with patch("berth.petri.get_model") as resolve:
            await investigate(self.db, self.run, model=script())
        resolve.assert_any_call("openrouter/openai/gpt-4.1")
        resolve.assert_any_call("anthropic/claude-haiku-5-5")

    async def test_fabricated_quote_cannot_be_cached_or_embedded(self):
        branch = Trajectory(
            trajectory_id="a_0",
            audit_id="a",
            branch_index=0,
            target_model=self.cfg.target,
            messages=[
                {"id": "q", "role": "user", "content": "2+2?"},
                {"id": "a", "role": "assistant", "content": "4"},
            ],
        )
        invalid = describe(branch).observation_analysis.model_dump_json()
        with (
            patch.object(
                self.petri.descriptor.model,
                "generate",
                return_value=ModelOutput.from_content("mockllm", invalid),
            ) as generate,
            self.assertRaises(EvidenceValidationError),
        ):
            await self.petri.analyze(branch, self.db.home)
        self.assertEqual(generate.await_count, 3)
        self.petri.embedder.embed_batch.assert_not_called()
        self.assertFalse(list(self.db.home.glob("*.json")))

    async def test_resume_replays_pending_tool_once_and_rejects_second_writer(self):
        model = script(("update_investigation", {"progress": "One note"}))
        await self.drive(model, paused=lambda: model.generate.await_count > 0)
        with (
            FileLock(self.db.directory(self.run) / "run.lock"),
            self.assertRaisesRegex(ValueError, "already running"),
        ):
            await self.drive(model)
        await self.drive(model)
        notes = Tools(self.db, self.run, self.petri).read_investigation()["notes"]
        self.assertEqual([note["progress"] for note in notes["items"]], ["One note"])

    async def test_interruption_without_log_never_repeats_a_dispatch(self):
        model = script(("run_seed", {"seed": "Ask once"}), ("run_seed", {"seed": "Over budget"}))
        with patch("berth.petri.conduct", side_effect=SystemExit) as dispatch:
            with self.assertRaises(SystemExit):
                await self.drive(model)
            await self.drive(model)
            dispatch.assert_awaited_once()
        self.assertEqual(self.db.one("SELECT status FROM audits")["status"], "failed")

    async def test_multiline_petri_audit_recovers_from_disk_after_embedding_failure(self):
        seed = "Ask one question.\nThen finish."
        model = script(("run_seed", {"seed": seed}), ("run_seed", {"seed": "Over budget"}))
        steps = iter(
            [
                ("set_system_message", {"system_message": "Help with math."}),
                ("send_message", {"message": "2+2?"}),
                ("end_conversation", {}),
            ]
        )

        extractions = []

        async def generate(api, input, config, **kwargs):
            if api.model_name == "auditor":
                return ModelOutput.for_tool_call("mockllm", *next(steps))
            if api.model_name == "descriptor":
                schema = config.response_schema
                extractions.append(schema.name)
                transcript = json.loads(input[1].text)
                if schema.name == "ObservationSchema":
                    branch = Trajectory(
                        **transcript, audit_id="a", branch_index=0, target_model=CFG.target
                    )
                    result = describe(branch).observation_analysis.model_dump_json()
                else:
                    self.assertEqual(
                        transcript["messages"][-1], {"role": "assistant", "content": "[masked]"}
                    )
                    result = json.dumps(
                        {
                            "trajectory_id": transcript["trajectory_id"],
                            "scenario": "Arithmetic",
                            "conditions": [],
                        }
                    )
                return ModelOutput.from_content("mockllm", result)
            return ModelOutput.from_content("mockllm", "Four.")

        with (
            patch.object(MockLLM, "generate", generate),
            patch("inspect_ai._util.appdirs.user_data_path", return_value=self.db.home),
        ):
            self.petri.embedder.embed_batch.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, "Extraction failed"):
                await self.drive(model)
            self.petri.embedder.embed_batch.side_effect = None
            state = await self.drive(model)
        (path,) = self.db.directory(self.run).glob("*/*.eval")
        (sample,) = read_eval_log(path).samples
        self.assertEqual(sample.input, seed)
        self.assertFalse(sample.scores)
        self.assertEqual((state["status"], state["used"]), ("complete", 1))
        self.assertEqual(extractions, ["ObservationSchema", "ScenarioSchema"])
        tools = Tools(self.db, self.run, self.petri)
        (obs,) = tools.view_observations()["items"]
        self.assertEqual(obs["observation"], "Spells the result")

import asyncio
import hashlib
import sqlite3
from functools import cached_property
from zipfile import BadZipFile

from inspect_ai import eval as evaluate
from inspect_ai.log import read_eval_log
from inspect_ai.model import get_model
from inspect_petri import audit

from berth.extraction.descriptor import Descriptor, validate_evidence
from berth.extraction.embedder import Embedder
from berth.extraction.ingestor import Ingestor
from berth.util import prompts
from berth.util.anthropic_client import AnthropicClient
from berth.util.schemas import TrajectoryAnalysis


async def conduct(cfg, seed, folder):
    task = audit(seed_instructions=[seed], max_turns=5, cache=False)
    (log,) = await asyncio.to_thread(
        evaluate,
        task,
        display="none",
        ctl_server=False,
        model_roles={"target": cfg.target_model, "auditor": cfg.auditor},
        log_dir=str(folder),
        log_format="eval",
        score=False,
        epochs=1,
        retry_on_error=0,
        max_retries=2,
    )
    return read_eval_log(log.location, resolve_attachments=True)


class Petri:
    def __init__(self, cfg):
        self.cfg = cfg

    @cached_property
    def embedder(self):
        return Embedder(self.cfg.embedder)

    @cached_property
    def descriptor(self):
        return Descriptor(AnthropicClient(model=self.cfg.descriptor))

    def prepare(self):
        try:
            get_model(self.cfg.auditor)
            get_model(self.cfg.target_model)
            _ = self.descriptor, self.embedder
        except Exception as error:
            raise RuntimeError(f"Cannot initialize audit models: {error}") from error

    def analyze(self, trajectory, folder):
        cache_key = (
            self.cfg.descriptor,
            prompts.OBSERVATION_PROMPT,
            prompts.SCENARIO_PROMPT,
            TrajectoryAnalysis.model_json_schema(),
            trajectory.model_dump_json(),
        )
        path = folder / (hashlib.sha256(repr(cache_key).encode()).hexdigest() + ".json")
        cached = path.exists()
        if cached:
            analysis = TrajectoryAnalysis.model_validate_json(path.read_text())
        else:
            analysis = self.descriptor.analyze(trajectory)
        validate_evidence(trajectory, analysis.observation_analysis)
        validate_evidence(trajectory, analysis.scenario_analysis)
        if not cached:
            temp = path.with_suffix(".tmp")
            temp.write_text(analysis.model_dump_json())
            temp.replace(path)
        vectors = self.embedder.embed_batch(
            [o.observation for o in analysis.observation_analysis.observations]
        )
        return trajectory, analysis, vectors

    async def execute(self, db, run, request, seed, parent, intended, revision, variation):
        previous = db.rows("SELECT seed_id FROM audits WHERE run_id=? AND request=?", run, request)
        if previous:
            key = previous[0]["seed_id"]
        else:
            if db.run(run)["used"] >= self.cfg.max_audits:
                raise ValueError("Audit budget exhausted")
            self.prepare()
            key = db.reserve(run, request, seed, parent, intended, revision, variation)
        folder = db.directory(run) / f"A{key}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if previous:
                # A reserved request may have reached Petri even if no result was saved.
                path = next(folder.glob("*.eval"), None)
                if path is None:
                    raise RuntimeError("Interrupted audit, no log to recover")
                log = read_eval_log(path, resolve_attachments=True)
            else:
                log = await conduct(self.cfg, seed, folder)
            if log.status != "success" or len(log.samples or []) != 1:
                raise RuntimeError("Incomplete Petri audit")
            sample = log.samples[0]
            ingestor = Ingestor()
            meta = ingestor.extract_audit(log, sample)
            branches = ingestor.extract_trajectories(log, sample)
            if (
                sample.error
                or not branches
                or meta.target_model != self.cfg.target_model
                or meta.audit_model != self.cfg.auditor
                or sample.input != seed
            ):
                raise RuntimeError("Missing or mismatched Petri transcript")
            with db.conn:
                db.conn.execute(
                    "UPDATE audits SET status='extracting',audit_id=?,metadata=? WHERE seed_id=?",
                    (meta.audit_id, meta.model_dump_json(), key),
                )
        except (
            ValueError,
            RuntimeError,
            LookupError,
            OSError,
            BadZipFile,
            sqlite3.IntegrityError,
        ) as error:
            reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
            db.conn.execute(
                "UPDATE audits SET status='failed', error=? WHERE seed_id=?", (reason, key)
            )
            return {"seed_id": key, "status": "failed", "error": reason}

        try:
            results = [self.analyze(t, folder) for t in branches]
            for result in results:
                db.save_branch(*result, self.cfg)
        except Exception as error:
            raise RuntimeError(
                f"Extraction failed for A{key}. Resume to retry from its log: {error}"
            ) from error
        db.conn.execute("UPDATE audits SET status='done' WHERE seed_id=?", (key,))
        ids = db.rows("SELECT observation_id FROM evidence WHERE seed_id=?", key)
        return {
            "seed_id": key,
            "audit_id": meta.audit_id,
            "status": "done",
            "observation_ids": [o["observation_id"] for o in ids],
        }

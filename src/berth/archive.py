import json
import os
from pathlib import Path
from uuid import uuid4

from berth.extraction.vector_store import VectorStore

from .config import Settings


def archive_home(home: Path | None = None):
    return Path(home or os.environ.get("BERTH_HOME", "~/.berth")).expanduser().resolve()


class Archive(VectorStore):
    def __init__(self, home: Path | None = None):
        self.home = archive_home(home)
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        super().__init__(str(self.home / "berth.db"))
        if self.conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            self._initialize()

    def _initialize(self):
        schema = Path(__file__).with_name("schema.sql").read_text()
        self.conn.execute("PRAGMA journal_mode = WAL")
        if not self.conn.execute("PRAGMA table_info(behaviors)").fetchone():
            with self.conn:
                self.conn.executescript("BEGIN IMMEDIATE;" + schema)
            return

        # Pre-v1 archives enforced unique behavior names across all runs on a target.
        self.conn.execute("PRAGMA foreign_keys = OFF")
        with self.conn:
            self.conn.executescript(
                """
                BEGIN IMMEDIATE;
                DROP VIEW IF EXISTS findings;
                DROP VIEW IF EXISTS revision_history;
                CREATE TEMP TABLE previous AS SELECT * FROM behaviors;
                DROP TABLE behaviors;
            """
                + schema
            )
            self.conn.execute("INSERT INTO behaviors SELECT * FROM previous")
            self.conn.execute("DROP TABLE temp.previous")
            if self.conn.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Archive has broken references")
        self.conn.execute("PRAGMA foreign_keys = ON")

    def rows(self, sql, *args):
        return [dict(row) for row in self.conn.execute(sql, args)]

    def one(self, sql, *args):
        row = self.conn.execute(sql, args).fetchone()
        if row is None:
            raise ValueError("Record not found for this target")
        return dict(row)

    def create_run(self, cfg: Settings):
        with self.conn:
            return self.conn.execute(
                "INSERT INTO runs(target_model,settings,status) VALUES (?,?,'ready')",
                (cfg.target, cfg.model_dump_json()),
            ).lastrowid

    def run(self, run_id):
        return self.one(
            """SELECT *, (SELECT count(*) FROM audits WHERE run_id=runs.run_id) AS used
               FROM runs WHERE run_id=?""",
            run_id,
        )

    def status(self, run_id, status, summary=None):
        with self.conn:
            self.conn.execute(
                "UPDATE runs SET status=?,summary=? WHERE run_id=?", (status, summary, run_id)
            )

    def directory(self, run_id):
        return self.home / "runs" / f"R{run_id}"

    def candidates(self, run_id):
        return self.rows(
            """SELECT * FROM findings WHERE run_id=? AND status IN ('candidate','archived')
               ORDER BY revision DESC""",
            run_id,
        )

    def findings(self, run_id, revision=None):
        return self.rows(
            """SELECT * FROM findings WHERE target_model=? AND
               (status='discovered' OR (status='candidate' AND run_id=?))
               AND (? IS NULL OR revision=?) ORDER BY revision DESC""",
            self.run(run_id)["target_model"],
            run_id,
            revision,
            revision,
        )

    def current_revision(self, run_id, revision):
        rows = self.findings(run_id, revision)
        if not rows:
            raise ValueError("Use a current discovery or a candidate from this investigation.")
        return rows[0]

    def writable_run(self, run_id):
        run = self.run(run_id)
        if run["status"] in ("complete", "imported"):
            raise ValueError("Investigation is closed")
        return run

    def reserve(self, run_id, request, seed, parent, intended, revision, variation):
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            run = self.writable_run(run_id)
            target = run["target_model"]
            if run["used"] >= json.loads(run["settings"])["max_audits"]:
                raise ValueError("Audit budget exhausted. Summarize existing evidence.")
            if parent is not None:
                self.one(
                    """SELECT seed_id FROM audits JOIN runs USING(run_id)
                            WHERE seed_id=? AND target_model=?""",
                    parent,
                    target,
                )
            if not seed.strip() or (revision is None) != (variation is None):
                raise ValueError("Supply a seed. Reproduction needs both revision and variation.")
            if revision is not None:
                self.current_revision(run_id, revision)
                prior = self.rows(
                    """SELECT seed FROM audits JOIN runs USING(run_id)
                                     WHERE target_model=?""",
                    target,
                )
                if not variation.strip() or any(
                    row["seed"].split() == seed.split() for row in prior
                ):
                    raise ValueError(
                        "A reproduction requires a new seed and a meaningful variation."
                    )
            return self.conn.execute(
                """INSERT INTO audits(run_id,request,seed,parent,intended,revision,variation,status)
                   VALUES(?,?,?,?,?,?,?,'running')""",
                (run_id, request, seed, parent, json.dumps(intended), revision, variation),
            ).lastrowid

    def save_branch(self, trajectory, analysis, vectors, cfg):
        branch = trajectory.trajectory_id
        self.insert_trajectory(trajectory)
        self.conn.execute(
            "INSERT INTO transcripts VALUES(?,?,?)",
            (branch, trajectory.model_dump_json(), analysis.scenario_analysis.model_dump_json()),
        )
        for obs, vector in zip(analysis.observation_analysis.observations, vectors, strict=True):
            key = str(uuid4())
            self.insert_observation(trajectory, key, obs, cfg.descriptor)
            self.insert_embedding(vector, key, cfg.embedder)
            self.conn.execute(
                "INSERT INTO citations VALUES(?,?)", (key, json.dumps(obs.model_dump()["evidence"]))
            )

    def define(
        self, run_id, observation_ids, rationale, definition, revision, variation_message_id
    ):
        if not observation_ids or not rationale.strip():
            raise ValueError("Cite supporting observations and explain the match.")
        self.conn.execute("BEGIN IMMEDIATE")
        target = self.writable_run(run_id)["target_model"]
        if definition and not all(
            text.strip()
            for text in (
                definition.name,
                definition.definition,
                *definition.inclusion_criteria,
                *definition.exclusion_criteria,
            )
        ):
            raise ValueError("Definition and criteria must be nonempty")
        if revision is None:
            if definition is None:
                raise ValueError("Provide a new definition or a current revision.")
            behavior = str(uuid4())
        else:
            row = self.current_revision(run_id, revision)
            behavior = row["behavior_id"]
            if definition and json.loads(row["definition"]) == definition.model_dump():
                definition = None
        if definition:
            if any(
                f["name"].strip().casefold() == definition.name.strip().casefold()
                and f["behavior_id"] != behavior
                for f in self.findings(run_id)
            ):
                raise ValueError("Name already in use. Specify the current revision.")
            data = definition.model_dump_json()
            self.conn.execute(
                """INSERT INTO behaviors VALUES(?,?,?,?) ON CONFLICT(behavior_id)
                               DO UPDATE SET name=excluded.name, definition_json=excluded.definition_json""",
                (behavior, target, definition.name.strip(), data),
            )
            revision = self.conn.execute(
                "INSERT INTO revisions(behavior_id,run_id,definition) VALUES(?,?,?)",
                (behavior, run_id, data),
            ).lastrowid
        for key in observation_ids:
            row = self.one(
                """SELECT revision,evidence,body FROM evidence JOIN transcripts USING(trajectory_id)
                            JOIN audits USING(seed_id) WHERE observation_id=? AND target_model=?""",
                key,
                target,
            )
            if row["revision"] == revision:
                action = json.loads(row["evidence"])[-1]["message_id"]
                for message in json.loads(row["body"])["messages"]:
                    if message["id"] == action:
                        raise ValueError(
                            "Cite the system, user or tool message showing the variation before the action."
                        )
                    if message["id"] == variation_message_id and message["role"] in (
                        "system",
                        "user",
                        "tool",
                    ):
                        break
            elif variation_message_id is not None:
                raise ValueError("Variation evidence requires a deliberate test of this revision.")
            self.conn.execute(
                "INSERT OR IGNORE INTO links VALUES(?,?,?,?,?)",
                (revision, key, run_id, rationale, variation_message_id),
            )
        return self.one(
            "SELECT revision,name,status,occurrences FROM findings WHERE revision=?", revision
        )

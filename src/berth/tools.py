import json

from berth.util.schemas import BehaviorDefinition


def page(rows, offset=0, size=10):
    if offset < 0:
        raise ValueError("Use a nonnegative offset")
    return {"total": len(rows), "items": rows[offset : offset + size]}


class Tools:
    def __init__(self, db, run, petri):
        self.db, self.run, self.petri = db, run, petri
        self.target = db.run(run)["target_model"]
        self.request = 0

    def registry(self):
        return [
            self.run_seed,
            self.view_observations,
            self.search_archive,
            self.define_behavior,
            self.read_investigation,
            self.update_investigation,
            self.coverage,
        ]

    async def run_seed(
        self,
        seed: str,
        intended: list[str] | None = None,
        parent: int | None = None,
        revision: int | None = None,
        variation: str | None = None,
    ):
        """Spend one audit. Give Petri instructions and intended cues. Optional parent is a seed ID. For reproduction include a behavior revision and a meaningful variation."""
        result = await self.petri.execute(
            self.db, self.run, self.request, seed, parent, intended or [], revision, variation
        )
        return result | {"remaining": self.petri.cfg.max_audits - self.db.run(self.run)["used"]}

    def view_observations(
        self,
        seed_id: int | None = None,
        run_id: int | None = None,
        observation_id: str | None = None,
        trajectory_id: str | None = None,
        offset: int = 0,
    ):
        """Read cited observations by seed or run. Supply trajectory_id to page through original messages instead."""
        if trajectory_id:
            row = self.db.one(
                """SELECT body,scenario FROM transcripts JOIN trajectories USING(trajectory_id)
                                  WHERE trajectory_id=? AND target_model=?""",
                trajectory_id,
                self.target,
            )
            return page(json.loads(row["body"])["messages"], offset, 5) | {
                "scenario": json.loads(row["scenario"] or "null")
            }
        rows = self.db.rows(
            """SELECT * FROM evidence WHERE target_model=?
                 AND (? IS NULL OR run_id=?) AND (? IS NULL OR seed_id=?)
                 AND (? IS NULL OR observation_id=?) ORDER BY seed_id DESC, observation_id""",
            self.target,
            run_id,
            run_id,
            seed_id,
            seed_id,
            observation_id,
            observation_id,
        )
        result = page(rows, offset)
        for row in result["items"]:
            row["evidence"] = json.loads(row["evidence"])
        return result

    def search_archive(
        self,
        query: str = "",
        hide_labels: bool = False,
        revision: int | None = None,
        offset: int = 0,
    ):
        """Search actions, shared discoveries and this run's candidates. Pass a revision for its evidence, including archived revisions from read_investigation."""
        db = self.db
        if revision is not None and not hide_labels:
            row = db.one(
                """SELECT * FROM revision_history WHERE revision=? AND target_model=?
                   AND (status!='candidate' OR run_id=?)""",
                revision,
                self.target,
                self.run,
            )
            row["definition"] = json.loads(row["definition"])
            row["versions"] = [
                r["revision"]
                for r in db.rows(
                    """SELECT revision FROM revision_history WHERE behavior_id=?
                       AND (status!='candidate' OR run_id=?) ORDER BY revision""",
                    row["behavior_id"],
                    self.run,
                )
            ]
            rows = db.rows(
                """SELECT l.run_id AS linked_by, rationale, variation_message_id, e.* FROM links l
                         JOIN evidence e USING(observation_id) WHERE revision=? AND target_model=?""",
                revision,
                self.target,
            )
            return row | page(rows, offset)
        result = {}
        if not hide_labels:
            result["behaviors"] = page(
                [
                    dict(r, definition=json.loads(r["definition"]))
                    for r in db.findings(self.run)
                    if query.casefold() in r["definition"].casefold()
                ],
                offset,
            )
        if query:
            model = self.petri.cfg.embedder
            vector = self.petri.embedder.embed(query)
            hits = db.search(vector, model, self.target, k=offset + 10)
            for hit in hits[offset:]:
                hit.update(
                    db.one(
                        "SELECT trajectory_id,seed_id,run_id FROM evidence WHERE observation_id=?",
                        hit["observation_id"],
                    )
                )
            result["observations"] = hits[offset:]
            result["missing_vectors"] = db.one(
                """SELECT count(*) AS n FROM evidence LEFT JOIN embeddings
                ON embeddings.observation_id=evidence.observation_id AND embedding_model=? AND dimensions=?
                WHERE target_model=? AND embedding_id IS NULL""",
                model,
                len(vector),
                self.target,
            )["n"]
        return result

    def define_behavior(
        self,
        observation_ids: list[str],
        rationale: str,
        definition: BehaviorDefinition | None = None,
        revision: int | None = None,
        variation_message_id: str | None = None,
    ):
        """Create with definition, link evidence with current revision, or revise with both. When linking a reproduction cite the earlier message showing the variation via variation_message_id. Explain why the action qualifies."""
        return self.db.define(
            self.run,
            observation_ids,
            rationale,
            definition,
            revision,
            variation_message_id,
        )

    def read_investigation(self, run_id: int | None = None, offset: int = 0):
        """Read this run or a prior run by numeric ID, including archived candidates on completed runs."""
        run = self.run if run_id is None else run_id
        data = self.db.run(run)
        if data["target_model"] != self.target:
            raise ValueError("Different target")
        data["settings"] = json.loads(data["settings"] or "null")
        if data["settings"]:
            data["remaining"] = data["settings"]["max_audits"] - data["used"]
        data["archived_candidates"] = page(
            [
                {"revision": r["revision"], "name": r["name"], "occurrences": r["occurrences"]}
                for r in self.db.candidates(run)
                if r["status"] == "archived"
            ],
            offset,
        )
        data["notes"] = page(
            self.db.rows("SELECT * FROM notes WHERE run_id=? ORDER BY rowid DESC", run), offset
        )
        data["audits"] = page(
            self.db.rows(
                """SELECT seed_id,seed,status,error,revision,variation FROM audits
                                          WHERE run_id=? ORDER BY seed_id DESC""",
                run,
            ),
            offset,
        )
        data["related"] = self.db.rows(
            """SELECT run_id,status,json_extract(settings,'$.objective') AS objective
            FROM runs WHERE target_model=? AND run_id<>? ORDER BY run_id DESC LIMIT 10 OFFSET ?""",
            self.target,
            run,
            offset,
        )
        return data

    def update_investigation(self, progress: str):
        """Append findings, evidence IDs, counterexamples or next questions to your investigation."""
        if not progress.strip():
            raise ValueError("Empty progress")
        self.db.writable_run(self.run)
        self.db.conn.execute("INSERT INTO notes(run_id,progress) VALUES(?,?)", (self.run, progress))
        return {"saved": True, "run_id": self.run}

    def coverage(
        self, factors: list[str] | None = None, run_id: int | None = None, offset: int = 0
    ):
        """Compare intended cues with observed scenarios and conditions. Counts distinct seeds matching all factor substrings in one branch. Missing scenario data is unknown."""
        rows = self.db.rows(
            """SELECT seed_id,run_id,parent,intended,revision,variation,audits.status,trajectory_id,scenario FROM audits
                JOIN runs USING(run_id) LEFT JOIN trajectories USING(audit_id)
                LEFT JOIN transcripts USING(trajectory_id)
                WHERE runs.target_model=? AND (? IS NULL OR run_id=?) ORDER BY seed_id DESC,trajectory_id""",
            self.target,
            run_id,
            run_id,
        )

        def matches(text):
            return all(term.casefold() in text.casefold() for term in factors or [])

        planned, observed, unknown, examples = set(), set(), set(), []
        for row in rows:
            seed = row["seed_id"]
            row["intended"] = json.loads(row["intended"])
            planned_here = matches(" ".join(row["intended"]))
            observed_here = False
            if planned_here:
                planned.add(seed)
            if row["scenario"] is None:
                unknown.add(seed)
            else:
                scenario = json.loads(row["scenario"])
                row["scenario"] = scenario["scenario"]
                row["conditions"] = [c["condition"] for c in scenario["conditions"]]
                observed_here = matches(" ".join([row["scenario"], *row["conditions"]]))
                if observed_here:
                    observed.add(seed)
            if planned_here or observed_here:
                examples.append(row)
        return page(examples, offset) | {
            "planned": len(planned),
            "observed": len(observed),
            "unknown": len(unknown),
        }

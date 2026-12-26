"""Export the local archive as one self-contained, read-only HTML document."""

import json
import sqlite3
import webbrowser
from base64 import b64encode
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import numpy as np

from .archive import archive_home
from .extraction.vector_store import VectorStore

STATIC = Path(__file__).with_name("static")


def rows(db, sql, *decode):
    result = []
    for record in db.execute(sql):
        row = dict(record)
        for key in decode:
            if row[key]:
                row[key] = json.loads(row[key])
        result.append(row)
    return result


def catalog(db):
    return {
        "runs": rows(db, "SELECT * FROM runs ORDER BY run_id DESC", "settings"),
        "notes": rows(db, "SELECT * FROM notes ORDER BY rowid"),
        "events": rows(db, "SELECT run_id, message FROM events ORDER BY id", "message"),
        "audits": rows(
            db,
            """
            SELECT seed_id, run_id, request, seed, parent, intended, revision, variation, status, audit_id,
                   error, json_extract(metadata,'$.seed_id') AS label,
                   json_extract(metadata,'$.audit_model') AS auditor
            FROM audits ORDER BY seed_id""",
            "intended",
        ),
        "trajectories": rows(
            db,
            """
            SELECT t.*, a.run_id, a.seed_id, s.scenario,
                   json_extract(s.body, '$.branch_index') AS branch,
                   json_extract(s.body, '$.messages') AS messages
            FROM trajectories t LEFT JOIN audits a USING(audit_id)
            LEFT JOIN transcripts s USING(trajectory_id)
            ORDER BY a.run_id DESC, a.seed_id, branch, t.trajectory_id""",
            "scenario",
            "messages",
        ),
        "observations": rows(
            db,
            """
            SELECT o.*, c.evidence FROM observations o LEFT JOIN citations c USING(observation_id)
            ORDER BY o.rowid""",
            "evidence",
        ),
        "revisions": rows(
            db, "SELECT * FROM revision_history ORDER BY revision DESC", "definition"
        ),
        "links": rows(db, "SELECT * FROM links ORDER BY revision DESC"),
        "embeddings": rows(db, "SELECT * FROM embeddings ORDER BY embedding_id"),
    }


def projection(matrix):
    """Project unit vectors onto their first two principal components."""
    centered = matrix - matrix.mean(axis=0)
    coordinates = np.zeros((len(matrix), 2))
    variance = np.zeros(2)
    total = np.sum(centered**2)
    if len(matrix) > 1 and total > 1e-12:
        _, singular, axes = np.linalg.svd(centered, full_matrices=False)
        # Ignore numerically flat axes, especially for just two observations.
        rank = int(np.count_nonzero(singular[:2] > singular[0] * 1e-10))
        axes = axes[:rank]
        # Fix the arbitrary sign of each axis for a consistent orientation.
        signs = np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)])
        coordinates[:, :rank] = centered @ (axes * signs[:, None]).T
        variance[:rank] = singular[:rank] ** 2 / total
    return coordinates, variance.tolist()


def project_embeddings(data):
    targets = {t["trajectory_id"]: t["target_model"] for t in data["trajectories"]}
    observations = {
        o["observation_id"]: targets[o["trajectory_id"]] for o in data["observations"]
    }
    spaces = defaultdict(list)
    for e in data["embeddings"]:
        target = observations[e["observation_id"]]
        vector = VectorStore.deserialize(e.pop("vector")).astype(float)
        norm = np.linalg.norm(vector)
        if np.isfinite(norm) and norm > 0:
            spaces[target, e["embedding_model"], e["dimensions"]].append(
                (e, vector / norm)
            )

    data["embeddings"] = []
    for group in spaces.values():
        entries, vectors = zip(*group)
        xy, variance = projection(np.stack(vectors))
        for e, vector, (x, y) in zip(entries, vectors, xy):
            # Keep the full dimensions for exact cosine ranking within UI filters.
            encoded = b64encode(vector.astype("<f4").tobytes()).decode("ascii")
            data["embeddings"].append(
                dict(e, x=x, y=y, variance=variance, vector=encoded)
            )


def snapshot(path, run=None):
    # Archive() initializes and migrates. Viewing an archive must never do either.
    if not path.is_file():
        raise ValueError("No archive yet. Start an investigation with berth run.")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        data = catalog(db)
    if run and not any(r["run_id"] == run for r in data["runs"]):
        raise ValueError(f"Run R{run} not found")
    data["initialRun"] = run
    project_embeddings(data)
    # A literal closing script tag terminates even an application/json block.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return Template((STATIC / "index.html").read_text()).substitute(
        data=payload,
        script=(STATIC / "view.js").read_text(),
        styles=(STATIC / "view.css").read_text(),
        licenses=(STATIC / "licenses.txt").read_text(),
    )


def view(run=None, output=None, open_browser=True):
    home = archive_home()
    destination = output.expanduser().absolute() if output else home / "view.html"
    if destination.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Choose an output path ending in .html or .htm")
    html = snapshot(home / "berth.db", run)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Write privately and replace atomically, including when refreshing a snapshot.
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "view.html"
        temporary.touch(mode=0o600)
        temporary.write_text(html, encoding="utf-8")
        temporary.replace(destination)
    print(destination)
    if open_browser:
        webbrowser.open(destination.as_uri())

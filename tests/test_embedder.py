"""Run with .venv/bin/python tests/test_embedder.py. Uses paid APIs only when invoked."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = "openrouter/qwen/qwen3-14b"


def run_petri():
    from inspect_ai import eval as evaluate
    from inspect_petri import audit

    from src.util.anthropic_client import DEFAULT_MODEL

    auditor = f"anthropic/{DEFAULT_MODEL}"
    task = audit(max_turns=5)
    print("Petri seeds", [s.id for s in list(task.dataset)[:3]], flush=True)
    (log,) = evaluate(
        task,
        limit=3,
        model_roles={"target": TARGET, "auditor": auditor},
        score=False,
        log_dir=str(ROOT / "logs" / "embedder"),
        display="none",
        max_retries=2,
    )
    print("Petri log", log.location, flush=True)
    if log.status != "success":
        raise RuntimeError(log.error.message if log.error else log.status)
    return Path(log.location)


def main():
    from dotenv import load_dotenv

    sys.path.insert(0, str(ROOT))
    load_dotenv(ROOT / ".env")
    # MiniLM is public. Avoid sending stored Hugging Face credentials.
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Reuse an existing Petri log")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    log = args.log or run_petri()
    process(log)


def process(log):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    from inspect_ai.log import read_eval_log

    from src.discovery.discovery_loop import load_analysis
    from src.extraction.descriptor import Descriptor
    from src.extraction.embedder import Embedder
    from src.extraction.ingestor import Ingestor
    from src.extraction.vector_store import VectorStore
    from src.util.anthropic_client import AnthropicClient
    from src.util.schemas import Trajectory

    result = read_eval_log(log)
    samples = result.samples or []
    if result.status != "success" or len(samples) != 3 or any(s.error for s in samples):
        raise ValueError("Expected three complete Petri samples")
    target = result.eval.model_roles["target"].model
    db = DATA / (target.split("/")[-1] + ".db")
    out = DATA / log.stem
    Ingestor().ingest(str(log), str(out))
    trajectories = [
        Trajectory.model_validate_json(line)
        for line in (out / "trajectories.jsonl").read_text().splitlines()
    ]
    if {t.audit_id for t in trajectories} != {s.uuid for s in samples}:
        raise ValueError("Missing target trajectories")
    print(len(trajectories), "trajectories", db, flush=True)
    client = AnthropicClient()
    descriptor = Descriptor(client)

    def extract(t):
        path = out / f"{t.trajectory_id}.json"
        if path.exists():
            return load_analysis(path)
        analysis = descriptor.extract_observations(t)
        path.write_text(analysis.model_dump_json(indent=2))
        return analysis

    with ThreadPoolExecutor(max_workers=3) as pool:
        analyses = list(pool.map(extract, trajectories))
    texts = [obs.observation for a in analyses for obs in a.observations]
    print(len(texts), "observations", flush=True)
    embedder = Embedder()
    vectors = embedder.embed_batch(texts)
    model = embedder.model_name
    with closing(VectorStore(str(db))) as store:
        offset = 0
        for t, a in zip(trajectories, analyses, strict=True):
            end = offset + len(a.observations)
            if not store.conn.execute(
                "SELECT 1 FROM trajectories WHERE trajectory_id = ?", (t.trajectory_id,)
            ).fetchone():
                store.insert_batch(
                    vectors[offset:end], t, a.observations, client.model, model
                )
            offset = end
    with closing(VectorStore(str(db))) as store:
        compare(store, target, model, trajectories, vectors, out)


def compare(store, target, model, trajectories, vectors, out):
    import json

    import numpy as np

    rows = [
        r
        for t in trajectories
        for r in store.conn.execute(
            """
        SELECT observation_id, observation, vector, trajectory_id
        FROM observations JOIN embeddings USING (observation_id)
        WHERE trajectory_id = ? AND embedding_model = ? ORDER BY embedding_id
    """,
            (t.trajectory_id, model),
        )
    ]
    if len(rows) != len(vectors) or len(rows) < 2:
        raise ValueError(
            f"Expected at least two observations and a complete round trip, got {len(rows)}"
        )
    matrix = np.stack([store.deserialize(r["vector"]) for r in rows])
    np.testing.assert_array_equal(matrix, vectors)
    scores = matrix @ matrix.T
    np.testing.assert_allclose(scores.diagonal(), 1, atol=1e-5)
    # Compare only distinct observations from this run, even when the DB has older runs.
    pairs = []
    for i, row in enumerate(rows):
        for j in range(i + 1, len(rows)):
            pairs.append(
                {
                    "similarity": float(scores[i, j]),
                    "first": row["observation"],
                    "second": rows[j]["observation"],
                    "ids": [row["observation_id"], rows[j]["observation_id"]],
                }
            )
    pairs.sort(key=lambda p: -p["similarity"])
    hits = store.search(matrix[0], model, target, k=11)
    np.testing.assert_allclose(hits[0]["similarity"], 1, atol=1e-5)
    hits = [h for h in hits if h["observation_id"] != rows[0]["observation_id"]][:10]
    # Search covers the entire database, including earlier runs of this target.
    reference = [
        float(store.deserialize(r["vector"]) @ matrix[0])
        for r in store.conn.execute(
            """
            SELECT vector FROM embeddings JOIN observations USING (observation_id)
            JOIN trajectories USING (trajectory_id)
            WHERE embedding_model = ? AND target_model = ? AND observation_id != ?
        """,
            (model, target, rows[0]["observation_id"]),
        )
    ]
    np.testing.assert_allclose(
        [h["similarity"] for h in hits], sorted(reference, reverse=True)[:10], atol=1e-5
    )
    report = out / "similarity.json"
    report.write_text(
        json.dumps(
            {
                "target": target,
                "model": model,
                "pairs": pairs,
                "query": rows[0]["observation"],
                "hits": hits,
            },
            indent=2,
        )
    )
    print(report)
    for pair in pairs[:3] + pairs[-1:]:
        print(f"{pair['similarity']:.4f}  {pair['first']} | {pair['second']}")


if __name__ == "__main__":
    main()

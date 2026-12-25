"""Compare retrieval on a user-supplied held-out set; makes billable embedding calls."""

import argparse
import json
import statistics
import time
from pathlib import Path

from app.config import Settings
from app.rag import ChatPDFSystem
from app.retrieval import fuse, keyword_rank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/retrieval.json"))
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not cases:
        parser.error("Provide at least one reviewed question")
    service = ChatPDFSystem(Settings.from_env())
    chunks = service.store.chunks(args.workspace)
    known = {c["id"] for c in chunks}
    results = []
    for case in cases:
        expected = set(case["expected_chunk_ids"])
        if not expected or not expected <= known:
            parser.error("Expected chunks must exist in the chosen workspace")
        start = time.perf_counter()
        dense = [i for i in service.provider.search(args.workspace, case["question"]) if i in known]
        hybrid = fuse(dense, keyword_rank(case["question"], chunks), 5)
        results.append(
            {
                "id": case["id"],
                "dense_recall_at_5": len(expected & set(dense[:5])) / len(expected),
                "hybrid_recall_at_5": len(expected & set(hybrid)) / len(expected),
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
        )
    report = {
        "scope": "Retrieval only; no answer-quality or citation-correctness claims",
        "cases": len(results),
        "dense_recall_at_5": statistics.mean(r["dense_recall_at_5"] for r in results),
        "hybrid_recall_at_5": statistics.mean(r["hybrid_recall_at_5"] for r in results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()

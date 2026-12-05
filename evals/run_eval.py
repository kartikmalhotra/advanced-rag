"""Evaluate retrieval using JSONL rows: {"query":..., "relevant_terms":[...]}.

Each term can be a source filename or a phrase expected in a retrieved passage.
Example: python evals/run_eval.py evals/sample.jsonl --k 5
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.providers import OpenAICompatible
from rag.retrieval import retrieve
from rag.config import settings


async def main(path, k):
    if k < 1:
        raise SystemExit("--k must be at least 1")
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("query"), str) or not row["query"].strip():
            raise SystemExit(f"{path}:{line_number}: each row needs a non-empty string 'query'")
        terms = row.get("relevant_terms")
        if not isinstance(terms, list) or not terms or any(not isinstance(term, str) or not term.strip() for term in terms):
            raise SystemExit(f"{path}:{line_number}: 'relevant_terms' must be a non-empty list of strings")
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no evaluation cases found")
    model = OpenAICompatible()
    rr, count, failures = 0.0, 0, 0
    try:
        for row in rows:
            results = await retrieve(row["query"], model, k)
            gold = [str(x).lower() for x in row.get("relevant_terms", [])]
            hits = [i for i, item in enumerate(results[:k], 1) if any(term in item["document_name"].lower() or term in item["text"].lower() for term in gold)]
            hit = bool(hits)
            rr += 1 / hits[0] if hits else 0
            count += int(hit)
            failures += int(not hit)
            print(json.dumps({"query": row["query"], "hit": hit, "first_relevant_rank": hits[0] if hits else None,
                              "retrieved": [x["document_name"] for x in results[:k]]}, ensure_ascii=False))
    finally:
        await model.close()
    total = len(rows)
    print(json.dumps({"cases": total, f"hit_rate@{k}": round(count / total, 4),
                      f"mrr@{k}": round(rr / total, 4), "misses": failures,
                      "note": "A hit means any relevant term matched a retrieved passage or filename."}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="evals/sample.jsonl")
    parser.add_argument("--k", type=int, default=settings.top_k)
    args = parser.parse_args()
    asyncio.run(main(args.dataset, args.k))

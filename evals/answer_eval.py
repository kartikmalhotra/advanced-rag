"""Measure answer and citation signals against a labeled JSONL dataset.

Each row has a question and one or both of expected_terms/relevant_terms.
The lexical checks are regression signals, not semantic quality judgments.
"""
import argparse
import asyncio
import getpass
import json
import os
import re
from pathlib import Path

import httpx


CITATION = re.compile(r"\[(S\d+)\]")


def load_cases(path):
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
            raise SystemExit(f"{path}:{line_number}: each row needs a non-empty string 'question'")
        for field in ("expected_terms", "relevant_terms"):
            terms = row.get(field, [])
            if not isinstance(terms, list) or any(not isinstance(x, str) or not x.strip() for x in terms):
                raise SystemExit(f"{path}:{line_number}: '{field}' must be a list of non-empty strings")
        if not row.get("expected_terms") and not row.get("relevant_terms"):
            raise SystemExit(f"{path}:{line_number}: add 'expected_terms' and/or 'relevant_terms'")
        cases.append(row)
    if not cases:
        raise SystemExit(f"{path}: no evaluation cases found")
    return cases


def matches_any(text, terms):
    lowered = text.lower()
    return [term for term in terms if term.lower() in lowered]


async def run_evaluation(base_url, cases, top_k, auth):
    results = []
    conversation_ids = []
    expected_total = expected_found = 0
    relevant_total = relevant_found = relevant_cited = 0
    citation_total = citation_valid = 0
    cleanup_failures = 0

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), auth=auth,
                                 timeout=httpx.Timeout(180, connect=10)) as client:
        try:
            for row in cases:
                response = await client.post("/api/ask", json={
                    "question": row["question"],
                    "top_k": top_k,
                })
                response.raise_for_status()
                answer = response.json()
                conversation_id = answer.get("conversation_id")
                if conversation_id:
                    conversation_ids.append(conversation_id)

                answer_text = answer.get("answer", "")
                sources = answer.get("sources", [])
                source_labels = {source.get("label") for source in sources}
                citations = CITATION.findall(answer_text)
                valid_citations = [label for label in citations if label in source_labels]
                citation_total += len(citations)
                citation_valid += len(valid_citations)

                expected = row.get("expected_terms", [])
                expected_hits = matches_any(answer_text, expected)
                expected_total += len(expected)
                expected_found += len(expected_hits)

                relevant = row.get("relevant_terms", [])
                matching_sources = {
                    source.get("label") for source in sources
                    if matches_any(f"{source.get('document', '')} {source.get('text', '')}", relevant)
                }
                relevant_hit = bool(matching_sources) if relevant else None
                cited_relevant_hit = bool(matching_sources.intersection(valid_citations)) if relevant else None
                if relevant:
                    relevant_total += 1
                    relevant_found += int(relevant_hit)
                    relevant_cited += int(cited_relevant_hit)

                results.append({
                    "question": row["question"],
                    "expected_terms_found": expected_hits,
                    "expected_terms_missing": [term for term in expected if term not in expected_hits],
                    "relevant_passage_found": relevant_hit,
                    "relevant_passage_cited": cited_relevant_hit,
                    "citations": citations,
                    "invalid_citations": [label for label in citations if label not in source_labels],
                    "source_documents": sorted({source.get("document", "") for source in sources}),
                })
        finally:
            for conversation_id in conversation_ids:
                try:
                    cleanup = await client.delete(f"/api/conversations/{conversation_id}")
                    cleanup.raise_for_status()
                except httpx.HTTPError:
                    cleanup_failures += 1

    return {
        "cases": len(results),
        "answer_term_coverage": round(expected_found / expected_total, 4) if expected_total else None,
        "relevant_passage_hit_rate": round(relevant_found / relevant_total, 4) if relevant_total else None,
        "cited_relevant_passage_rate": round(relevant_cited / relevant_total, 4) if relevant_total else None,
        "valid_citation_rate": round(citation_valid / citation_total, 4) if citation_total else None,
        "citation_count": citation_total,
        "cleanup_failures": cleanup_failures,
        "note": "Lexical regression signals only; review answer quality and evidence relevance by hand.",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG answers against labeled questions")
    parser.add_argument("dataset", help="JSONL file with question and expected/relevant terms")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the running app")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--username", default=os.getenv("RAG_EVAL_USER", ""),
                        help="Basic Auth username; password is prompted or read from RAG_EVAL_PASSWORD")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")
    cases = load_cases(args.dataset)
    auth = None
    if args.username:
        password = os.getenv("RAG_EVAL_PASSWORD") or getpass.getpass("Basic Auth password: ")
        auth = (args.username, password)
    result = asyncio.run(run_evaluation(args.url, cases, args.top_k, auth))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["cleanup_failures"]:
        raise SystemExit("Could not remove all temporary evaluation conversations")


if __name__ == "__main__":
    main()

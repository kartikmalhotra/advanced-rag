import json
import math

from .config import settings
from .db import connect


def cosine(a, b):
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def lexical_candidates(query, limit):
    # FTS5 syntax is intentionally built from quoted tokens, not raw user syntax.
    terms = [x.replace('"', '""') for x in query.split() if x.strip()]
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms[:24])
    with connect() as db:
        try:
            rows = db.execute("""SELECT c.*,d.name AS document_name,bm25(chunks_fts) AS rank
              FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.chunk_id
              JOIN documents d ON d.id=c.document_id WHERE chunks_fts MATCH ?
              ORDER BY rank LIMIT ?""", (expression, limit)).fetchall()
            return [dict(row) for row in rows]
        except Exception:
            return []


async def retrieve(query: str, models, top_k=None):
    top_k = top_k or settings.top_k
    vector = (await models.embed([query]))[0]
    with connect() as db:
        rows = db.execute("""SELECT c.*,d.name AS document_name FROM chunks c
          JOIN documents d ON d.id=c.document_id WHERE d.status='ready' AND c.embedding IS NOT NULL""").fetchall()
    dense = []
    for row in rows:
        item = dict(row)
        item["dense_score"] = cosine(vector, json.loads(item["embedding"]))
        dense.append(item)
    dense.sort(key=lambda x: x["dense_score"], reverse=True)
    dense = dense[:settings.candidate_k]
    lexical = lexical_candidates(query, settings.candidate_k)
    fused = {}
    for rank, item in enumerate(dense, 1):
        fused[item["id"]] = {**item, "rrf": 1 / (60 + rank), "lexical_score": 0}
    for rank, item in enumerate(lexical, 1):
        existing = fused.get(item["id"], {**item, "rrf": 0, "dense_score": 0})
        existing["rrf"] += 1 / (60 + rank)
        existing["lexical_score"] = float(item.get("rank", 0))
        fused[item["id"]] = existing
    ranked = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)
    return ranked[:max(top_k, min(settings.candidate_k, top_k * 3))]


async def rerank(query, candidates, models, enabled=True):
    if not enabled or len(candidates) <= 1:
        return candidates
    numbered = "\n".join(f"[{i}] {x['text'][:900]}" for i, x in enumerate(candidates))
    prompt = ("Rank passage numbers by usefulness for answering the question. Return only a JSON array "
              "of integer indexes, best first. Do not invent indexes.\nQuestion: " + query + "\nPassages:\n" + numbered)
    try:
        raw = await models.chat([{"role": "user", "content": prompt}], temperature=0, max_tokens=200, purpose="rerank")
        start, end = raw.find("["), raw.rfind("]")
        indices = json.loads(raw[start:end + 1]) if start >= 0 else []
        ordered, seen = [], set()
        for index in indices:
            if isinstance(index, int) and 0 <= index < len(candidates) and index not in seen:
                ordered.append(candidates[index]); seen.add(index)
        ordered.extend(x for i, x in enumerate(candidates) if i not in seen)
        return ordered
    except Exception:
        return candidates

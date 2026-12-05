import hashlib
import io
import re
import uuid
from datetime import datetime, timezone

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from .config import settings
from .db import add_chunk, connect

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm", ".csv", ".json"}


def extract(name: str, payload: bytes) -> list[dict]:
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    if suffix == ".pdf":
        return [{"text": page.extract_text() or "", "page": i + 1, "heading": ""}
                for i, page in enumerate(PdfReader(io.BytesIO(payload)).pages)]
    if suffix == ".docx":
        doc = DocxDocument(io.BytesIO(payload))
        rows, heading = [], ""
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style and para.style.name.lower().startswith("heading"):
                heading = text
            rows.append({"text": text, "page": None, "heading": heading})
        for table in doc.tables:
            for row in table.rows:
                rows.append({"text": " | ".join(cell.text for cell in row.cells), "page": None, "heading": heading})
        return rows
    raw = payload.decode("utf-8-sig", errors="replace")
    if suffix in {".html", ".htm"}:
        soup = BeautifulSoup(raw, "html.parser")
        for node in soup(["script", "style", "nav", "footer"]):
            node.decompose()
        return [{"text": soup.get_text("\n", strip=True), "page": None, "heading": ""}]
    return [{"text": raw, "page": None, "heading": ""}]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start + size // 2, end), text.rfind("; ", start + size // 2, end))
            if boundary > start:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return pieces


async def ingest(name: str, payload: bytes, mime: str, models) -> dict:
    if len(payload) > settings.max_file_mb * 1024 * 1024:
        raise ValueError(f"File exceeds the {settings.max_file_mb} MB limit")
    digest = hashlib.sha256(payload).hexdigest()
    with connect() as db:
        prior = db.execute("SELECT id,name,status FROM documents WHERE sha256=?", (digest,)).fetchone()
        if prior:
            return {"id": prior["id"], "name": prior["name"], "status": "duplicate", "chunks": 0}
    extracted = extract(name, payload)
    chunks = []
    for section in extracted:
        for part in split_text(section["text"], settings.chunk_size, settings.chunk_overlap):
            chunks.append({**section, "text": part})
    if not chunks:
        raise ValueError("No readable text was found in this file")
    vectors = await models.embed([c["text"] for c in chunks])
    doc_id, now = str(uuid.uuid4()), datetime.now(timezone.utc).isoformat()
    with connect() as db:
        db.execute("INSERT INTO documents(id,name,mime_type,sha256,bytes,status,created_at) VALUES(?,?,?,?,?,'ready',?)",
                   (doc_id, name, mime, digest, len(payload), now))
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            add_chunk(db, str(uuid.uuid4()), doc_id, i, chunk["text"], chunk["page"], chunk["heading"], vector, {})
    return {"id": doc_id, "name": name, "status": "ready", "chunks": len(chunks)}

import asyncio
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal, Optional

from .config import settings
from .db import connect, init_db
from .engine import answer, prepare_answer, save_answer
from .ingest import ingest, SUPPORTED
from .providers import OpenAICompatible, ModelError
from .retrieval import retrieve


@asynccontextmanager
async def lifespan(app):
    init_db()
    app.state.models = OpenAICompatible()
    app.state.model_capacity = asyncio.Semaphore(settings.max_concurrent_model_jobs)
    yield
    await app.state.models.close()


basic_auth = HTTPBasic(auto_error=False)


def require_auth(request: Request, credentials: Optional[HTTPBasicCredentials] = Depends(basic_auth)):
    if request.url.path == "/healthz":
        return
    if not settings.auth_user:
        return
    valid_user = credentials is not None and secrets.compare_digest(
        credentials.username.encode("utf-8"), settings.auth_user.encode("utf-8"))
    valid_password = credentials is not None and secrets.compare_digest(
        credentials.password.encode("utf-8"), settings.auth_password.encode("utf-8"))
    if not (valid_user and valid_password):
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Basic"})


app = FastAPI(title="Advanced RAG", version="1.0.0", description="Hybrid retrieval and grounded answers over your documents",
              lifespan=lifespan, dependencies=[Depends(require_auth)],
              docs_url=None if settings.environment == "production" else "/docs",
              redoc_url=None if settings.environment == "production" else "/redoc",
              openapi_url=None if settings.environment == "production" else "/openapi.json")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    request_id = uuid.uuid4().hex
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logging.getLogger("rag.request").exception(
            "request failed id=%s method=%s path=%s", request_id, request.method, request.url.path)
        raise
    duration_ms = (time.perf_counter() - started) * 1000
    logging.getLogger("rag.request").info(
        "request id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id, request.method, request.url.path, response.status_code, duration_ms)
    response.headers["X-Request-ID"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if settings.environment == "production":
        response.headers.setdefault("Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; "
            "frame-ancestors 'none'; form-action 'self'")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
    return response


@asynccontextmanager
async def model_capacity(request: Request):
    semaphore = request.app.state.model_capacity
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=settings.model_queue_timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise HTTPException(429, "The model is busy; try again shortly", headers={"Retry-After": "5"}) from exc
    try:
        yield
    finally:
        semaphore.release()


class AskBody(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    conversation_id: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    rerank: Optional[bool] = None


class FeedbackBody(BaseModel):
    conversation_id: str
    message_id: Optional[str] = None
    rating: Literal[-1, 1]
    note: str = Field(default="", max_length=2000)


def models(request):
    return request.app.state.models


@app.get("/")
async def home():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz", include_in_schema=False)
async def healthz():
    with connect() as db:
        db.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/api/health")
async def health(request: Request):
    with connect() as db:
        docs = db.execute("SELECT count(*) FROM documents WHERE status='ready'").fetchone()[0]
        chunks = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    provider = "unavailable"
    try:
        # Avoid a model call just for health; report configured endpoint only.
        provider = settings.base_url
    except Exception:
        pass
    utility_model = settings.fast_chat_model or settings.chat_model
    return {"status": "ok", "provider": provider, "chat_model": settings.chat_model,
            "utility_model": utility_model, "embedding_model": settings.embed_model,
            "documents": docs, "chunks": chunks}


@app.get("/api/documents")
async def documents():
    with connect() as db:
        rows = db.execute("""SELECT d.id,d.name,d.mime_type,d.bytes,d.status,d.created_at,count(c.id) AS chunks
            FROM documents d LEFT JOIN chunks c ON c.document_id=d.id GROUP BY d.id ORDER BY d.created_at DESC""").fetchall()
    return [dict(r) for r in rows]


@app.post("/api/documents")
async def upload(request: Request, files: list[UploadFile] = File(...)):
    if len(files) > settings.max_upload_files:
        raise HTTPException(413, f"Upload is limited to {settings.max_upload_files} files at a time")
    results = []
    async with model_capacity(request):
        for file in files:
            try:
                data = await file.read(settings.max_file_mb * 1024 * 1024 + 1)
                result = await ingest(file.filename or "upload", data, file.content_type or "application/octet-stream", models(request))
                results.append(result)
            except (ValueError, ModelError) as exc:
                results.append({"name": file.filename, "status": "error", "error": str(exc)})
            except Exception:
                logging.exception("Failed to ingest uploaded document")
                results.append({"name": file.filename, "status": "error", "error": "Could not process this file"})
            finally:
                await file.close()
    return {"results": results}


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    with connect() as db:
        chunks = [r[0] for r in db.execute("SELECT id FROM chunks WHERE document_id=?", (document_id,)).fetchall()]
        exists = db.execute("SELECT id FROM documents WHERE id=?", (document_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "Document not found")
        db.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(x,) for x in chunks])
        db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        db.execute("DELETE FROM documents WHERE id=?", (document_id,))
    return {"deleted": document_id}


@app.post("/api/ask")
async def ask(body: AskBody, request: Request):
    async with model_capacity(request):
        try:
            return await answer(body.question, body.conversation_id, models(request), body.top_k, body.rerank)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ModelError as exc:
            raise HTTPException(502, str(exc)) from exc


@app.post("/api/ask/stream")
async def ask_stream(body: AskBody, request: Request):
    semaphore = request.app.state.model_capacity
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=settings.model_queue_timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise HTTPException(429, "The model is busy; try again shortly", headers={"Retry-After": "5"}) from exc
    try:
        prepared = await prepare_answer(body.question, body.conversation_id, models(request), body.top_k, body.rerank)
    except ValueError as exc:
        semaphore.release()
        raise HTTPException(404, str(exc)) from exc
    except ModelError as exc:
        semaphore.release()
        raise HTTPException(502, str(exc)) from exc
    except BaseException:
        semaphore.release()
        raise

    async def events():
        pieces = []
        try:
            async for piece in models(request).chat_stream(prepared["messages"]):
                pieces.append(piece)
                yield f"data: {json.dumps({'type': 'token', 'text': piece}, ensure_ascii=False)}\n\n"
            text = "".join(pieces)
            save_answer(prepared, text)
            done = {"type": "done", "answer": text, "conversation_id": prepared["conversation_id"],
                    "sources": prepared["sources"]}
            yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
        except ModelError as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
        except Exception:
            logging.getLogger("rag.models").exception("streaming answer failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'Answer generation failed'})}\n\n"
        finally:
            semaphore.release()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/retrieve")
async def debug_retrieve(body: AskBody, request: Request):
    async with model_capacity(request):
        try:
            rows = await retrieve(body.question, models(request), body.top_k or settings.top_k)
        except ModelError as exc:
            raise HTTPException(502, str(exc)) from exc
    return [{"chunk_id": x["id"], "document": x["document_name"], "text": x["text"],
             "dense_score": round(x.get("dense_score", 0), 5), "lexical_rank": x.get("lexical_score", 0),
             "fused_score": round(x.get("rrf", 0), 5)} for x in rows]


@app.get("/api/conversations")
async def conversations():
    with connect() as db:
        return [dict(r) for r in db.execute("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100").fetchall()]


@app.get("/api/conversations/{conversation_id}")
async def conversation(conversation_id: str):
    with connect() as db:
        conv = db.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not conv:
            raise HTTPException(404, "Conversation not found")
        messages = [dict(r) for r in db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at", (conversation_id,)).fetchall()]
    for row in messages:
        row["sources"] = json.loads(row["sources"])
    return {"conversation": dict(conv), "messages": messages}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    with connect() as db:
        db.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
        changed = db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount
    if not changed:
        raise HTTPException(404, "Conversation not found")
    return {"deleted": conversation_id}


@app.post("/api/feedback")
async def feedback(body: FeedbackBody):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as db:
        if not db.execute("SELECT id FROM conversations WHERE id=?", (body.conversation_id,)).fetchone():
            raise HTTPException(404, "Conversation not found")
        db.execute("INSERT INTO feedback(id,conversation_id,message_id,rating,note,created_at) VALUES(?,?,?,?,?,?)",
                   (str(uuid.uuid4()), body.conversation_id, body.message_id, body.rating, body.note, now))
    return {"saved": True}


@app.get("/api/settings")
async def public_settings():
    return {"top_k": settings.top_k, "candidate_k": settings.candidate_k, "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap, "rerank": settings.rerank,
            "chat_model": settings.chat_model,
            "utility_model": settings.fast_chat_model or settings.chat_model,
            "embedding_model": settings.embed_model,
            "supported_types": sorted(SUPPORTED)}

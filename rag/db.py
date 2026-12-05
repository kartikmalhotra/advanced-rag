import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .config import settings


@contextmanager
def connect():
    db = sqlite3.connect(settings.database, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("PRAGMA journal_mode=WAL")
    try:
        yield db
        db.commit()
    finally:
        db.close()


def init_db():
    Path(settings.database).parent.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, mime_type TEXT, sha256 TEXT UNIQUE NOT NULL,
          bytes INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'ready', created_at TEXT NOT NULL,
          metadata TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS chunks (
          id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          ordinal INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, heading TEXT,
          embedding TEXT, metadata TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(document_id, ordinal);
        CREATE TABLE IF NOT EXISTS conversations (
          id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
          id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
          role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS feedback (
          id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, message_id TEXT,
          rating INTEGER NOT NULL CHECK(rating IN (-1,1)), note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61');
        """)


def add_chunk(db, chunk_id, document_id, ordinal, text, page, heading, embedding, metadata):
    db.execute("INSERT INTO chunks(id,document_id,ordinal,text,page,heading,embedding,metadata) VALUES(?,?,?,?,?,?,?,?)",
               (chunk_id, document_id, ordinal, text, page, heading, json.dumps(embedding), json.dumps(metadata)))
    db.execute("INSERT INTO chunks_fts(chunk_id,text) VALUES(?,?)", (chunk_id, text))

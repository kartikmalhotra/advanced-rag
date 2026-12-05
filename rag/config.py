from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    environment: str = os.getenv("RAG_ENV", "development").lower()
    base_url: str = os.getenv("RAG_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    api_key: str = os.getenv("RAG_API_KEY", "ollama")
    auth_user: str = os.getenv("RAG_AUTH_USER", "")
    auth_password: str = os.getenv("RAG_AUTH_PASSWORD", "")
    chat_model: str = os.getenv("RAG_CHAT_MODEL", "qwen2.5:7b")
    fast_chat_model: str = os.getenv("RAG_FAST_CHAT_MODEL", "")
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
    database: str = os.getenv("RAG_DATABASE", "data/rag.sqlite3")
    upload_dir: str = os.getenv("RAG_UPLOAD_DIR", "data/uploads")
    top_k: int = int(os.getenv("RAG_TOP_K", "8"))
    candidate_k: int = int(os.getenv("RAG_CANDIDATE_K", "30"))
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "140"))
    rerank: bool = os.getenv("RAG_RERANK", "true").lower() == "true"
    max_file_mb: int = int(os.getenv("RAG_MAX_FILE_MB", "30"))
    max_upload_files: int = int(os.getenv("RAG_MAX_UPLOAD_FILES", "10"))
    max_concurrent_model_jobs: int = int(os.getenv("RAG_MAX_CONCURRENT_MODEL_JOBS", "1"))
    model_queue_timeout_seconds: int = int(os.getenv("RAG_MODEL_QUEUE_TIMEOUT_SECONDS", "30"))

    def __post_init__(self):
        if self.environment not in {"development", "production"}:
            raise ValueError("RAG_ENV must be 'development' or 'production'")
        if bool(self.auth_user) != bool(self.auth_password):
            raise ValueError("Set both RAG_AUTH_USER and RAG_AUTH_PASSWORD, or leave both empty")
        if self.environment == "production" and not (self.auth_user and self.auth_password):
            raise ValueError("Production mode requires RAG_AUTH_USER and RAG_AUTH_PASSWORD")
        if self.environment == "production" and len(self.auth_password) < 12:
            raise ValueError("RAG_AUTH_PASSWORD must be at least 12 characters in production")
        if self.top_k < 1 or self.candidate_k < self.top_k:
            raise ValueError("RAG_CANDIDATE_K must be at least RAG_TOP_K, and RAG_TOP_K must be positive")
        if self.chunk_size < 1 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be non-negative and smaller than RAG_CHUNK_SIZE")
        if self.max_file_mb < 1:
            raise ValueError("RAG_MAX_FILE_MB must be positive")
        if not 1 <= self.max_upload_files <= 100:
            raise ValueError("RAG_MAX_UPLOAD_FILES must be between 1 and 100")
        if self.max_concurrent_model_jobs < 1:
            raise ValueError("RAG_MAX_CONCURRENT_MODEL_JOBS must be positive")
        if self.model_queue_timeout_seconds < 1:
            raise ValueError("RAG_MODEL_QUEUE_TIMEOUT_SECONDS must be positive")


settings = Settings()
Path(settings.database).parent.mkdir(parents=True, exist_ok=True)
Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

"""
Application configuration loaded from environment variables.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    # ── Groq ──────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # ── RAG ───────────────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base"
    CHUNK_SIZE: int = 500          # characters per chunk
    CHUNK_OVERLAP: int = 50        # overlap between chunks
    TOP_K: int = 3                 # number of retrieval results
    CONFIDENCE_THRESHOLD: float = 0.35  # min similarity for confident answer

    # ── Conversation ──────────────────────────────────────
    MAX_MEMORY_MESSAGES: int = 10  # messages kept in short-term memory


settings = Settings()

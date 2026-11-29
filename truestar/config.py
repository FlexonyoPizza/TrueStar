"""Runtime settings, read from environment variables.

Locally, values come from a git-ignored `.env` file. On Streamlit
Community Cloud, values come from the app's Secrets panel: Streamlit exposes
every top-level secret as an environment variable, so the same code works in
both places. API keys are never stored in the repository.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(PROJECT_ROOT / ".env")

# Where analyzed products are saved and read from (overridable for testing).
PRODUCTS_DIR = Path(os.environ.get("TRUESTAR_PRODUCTS_DIR", str(DATA_DIR / "products")))


def _read_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    if value == "":
        return default
    return value


def _read_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if value == "":
        return default
    return int(value)


def _read_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    if value == "":
        return default
    return float(value)


@dataclass(frozen=True)
class Settings:
    """All tunable settings in one place. Defaults match the project proposal."""

    # --- LLM (decoder) ---
    # "anthropic" (hosted, primary) or "ollama" (open-weight, for comparison)
    llm_provider: str = "anthropic"
    anthropic_model: str = "claude-haiku-5-5"
    # Claude effort level: "low" keeps extraction fast and cheap.
    anthropic_effort: str = "low"
    ollama_model: str = "llama3.1:8b"
    ollama_host: str = "http://localhost:11434"
    llm_max_retries: int = 3
    llm_max_workers: int = 4

    # --- Encoder models ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"

    # --- Vector database ---
    # Empty means an in-memory ChromaDB; a path makes it persistent on disk.
    chroma_path: str = ""

    # --- Pipeline ---
    extraction_batch_size: int = 8
    max_upload_reviews: int = 300
    top_aspects: int = 6
    # Reviews retrieved per side (positive and critical) for each aspect.
    retrieval_k: int = 5
    # Two aspect phrases join one cluster when their cosine similarity is at least this.
    aspect_similarity_threshold: float = 0.70
    # A claim counts as entailed when the NLI entailment probability reaches this.
    nli_entailment_threshold: float = 0.50
    # "both" (NLI + LLM judge), "nli" or "llm"
    verification_mode: str = "both"


def load_settings() -> Settings:
    """Build Settings from environment variables, falling back to defaults."""
    defaults = Settings()
    return Settings(
        llm_provider=_read_str("TRUESTAR_LLM_PROVIDER", defaults.llm_provider).lower(),
        anthropic_model=_read_str("TRUESTAR_ANTHROPIC_MODEL", defaults.anthropic_model),
        anthropic_effort=_read_str("TRUESTAR_ANTHROPIC_EFFORT", defaults.anthropic_effort),
        ollama_model=_read_str("TRUESTAR_OLLAMA_MODEL", defaults.ollama_model),
        ollama_host=_read_str("OLLAMA_HOST", defaults.ollama_host),
        llm_max_retries=_read_int("TRUESTAR_LLM_MAX_RETRIES", defaults.llm_max_retries),
        llm_max_workers=_read_int("TRUESTAR_LLM_MAX_WORKERS", defaults.llm_max_workers),
        embedding_model=_read_str("TRUESTAR_EMBEDDING_MODEL", defaults.embedding_model),
        nli_model=_read_str("TRUESTAR_NLI_MODEL", defaults.nli_model),
        chroma_path=_read_str("TRUESTAR_CHROMA_PATH", defaults.chroma_path),
        extraction_batch_size=_read_int(
            "TRUESTAR_EXTRACTION_BATCH_SIZE", defaults.extraction_batch_size
        ),
        max_upload_reviews=_read_int("TRUESTAR_MAX_UPLOAD_REVIEWS", defaults.max_upload_reviews),
        top_aspects=_read_int("TRUESTAR_TOP_ASPECTS", defaults.top_aspects),
        retrieval_k=_read_int("TRUESTAR_RETRIEVAL_K", defaults.retrieval_k),
        aspect_similarity_threshold=_read_float(
            "TRUESTAR_ASPECT_SIMILARITY", defaults.aspect_similarity_threshold
        ),
        nli_entailment_threshold=_read_float(
            "TRUESTAR_NLI_THRESHOLD", defaults.nli_entailment_threshold
        ),
        verification_mode=_read_str("TRUESTAR_VERIFICATION_MODE", defaults.verification_mode),
    )


def llm_is_configured(settings: Settings) -> bool:
    """True when the selected LLM provider has what it needs to run."""
    if settings.llm_provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY", "").strip() != ""
    # Ollama needs no key; we only learn whether it is reachable when we call it.
    return settings.llm_provider == "ollama"

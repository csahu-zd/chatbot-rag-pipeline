"""Small environment-based settings module for the learning lab."""

from functools import lru_cache
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    app_name: str = "GenAI Learning Lab"
    environment: str = "development"
    provider: str = "hf_local"
    embedding_provider: str = "hf_local"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384
    debug: bool = True
    api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    """Read settings at startup; secrets are deliberately not part of this module yet."""
    debug_value = os.getenv("DEBUG", "true").strip().lower()
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "hf_local").strip().lower()
    if embedding_provider == "ollama":
        embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        embedding_dimensions = int(os.getenv("OLLAMA_EMBEDDING_DIMENSIONS", "768"))
    elif embedding_provider == "huggingface":
        embedding_model = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        embedding_dimensions = int(os.getenv("HF_EMBEDDING_DIMENSIONS", "768"))
    elif embedding_provider == "hf_local":
        embedding_model = os.getenv("HF_LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        embedding_dimensions = int(os.getenv("HF_LOCAL_EMBEDDING_DIMENSIONS", "384"))
    else:
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        embedding_dimensions = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
    return Settings(
        app_name=os.getenv("APP_NAME", "GenAI Learning Lab"),
        environment=os.getenv("ENVIRONMENT", "development"),
        provider=os.getenv("LLM_PROVIDER", "hf_local").strip().lower(),
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions,
        debug=debug_value in {"1", "true", "yes", "on"},
        api_key=os.getenv("API_KEY", ""),
    )

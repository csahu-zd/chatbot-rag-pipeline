"""Build the configured embedding provider lazily at application startup."""

from app.core.config import Settings
from app.embeddings.local import HashEmbeddingProvider


def create_embedding_provider(settings: Settings):
    if settings.embedding_provider == "hash":
        return HashEmbeddingProvider()
    if settings.embedding_provider == "openai":
        from app.embeddings.openai import OpenAIEmbeddingProvider
        return OpenAIEmbeddingProvider(settings.embedding_model, settings.embedding_dimensions)
    if settings.embedding_provider == "huggingface":
        from app.embeddings.huggingface import HuggingFaceEmbeddingProvider
        return HuggingFaceEmbeddingProvider(settings.embedding_model, settings.embedding_dimensions)
    if settings.embedding_provider == "hf_local":
        from app.embeddings.huggingface_local import LocalHuggingFaceEmbeddingProvider
        return LocalHuggingFaceEmbeddingProvider(settings.embedding_model, settings.embedding_dimensions)
    if settings.embedding_provider == "ollama":
        from app.embeddings.ollama import OllamaEmbeddingProvider
        return OllamaEmbeddingProvider(settings.embedding_model, settings.embedding_dimensions)
    raise ValueError("EMBEDDING_PROVIDER must be 'hash', 'openai', 'huggingface', 'hf_local', or 'ollama'")

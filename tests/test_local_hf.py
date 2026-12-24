from app.core.config import Settings
from app.embeddings.huggingface_local import LocalHuggingFaceEmbeddingProvider
from app.providers.factory import create_chat_provider


def test_local_huggingface_defaults_and_chat_provider_is_reused() -> None:
    settings = Settings()
    chat_provider = create_chat_provider(settings)
    embeddings = LocalHuggingFaceEmbeddingProvider(
        settings.embedding_model, settings.embedding_dimensions
    )

    assert settings.provider == "hf_local"
    assert chat_provider.model == "Qwen/Qwen3-1.7B"
    assert create_chat_provider(settings) is chat_provider
    assert embeddings.model == "sentence-transformers/all-MiniLM-L6-v2"
    assert embeddings.dimensions == 384

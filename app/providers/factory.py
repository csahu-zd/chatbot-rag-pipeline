"""Create the configured chat provider without changing the RAG pipeline."""

from functools import lru_cache

from app.core.config import Settings


@lru_cache(maxsize=8)
def create_chat_provider(settings: Settings):
    if settings.provider == "mock":
        print("mock")
        return None
    if settings.provider == "openai":
        from app.providers.openai_chat import OpenAIChatProvider
        print("OpenAIChatProvider")
        return OpenAIChatProvider()
    if settings.provider == "gemini_fallback":
        from app.providers.gemini_chat import GeminiWithLocalFallback
        print("GeminiWithLocalFallback")
        return GeminiWithLocalFallback()
    if settings.provider == "huggingface":
        from app.providers.huggingface_chat import HuggingFaceChatProvider
        print("HuggingFaceChatProvider")
        return HuggingFaceChatProvider()
    if settings.provider == "hf_local":
        from app.providers.huggingface_local import LocalHuggingFaceChatProvider
        print("LocalHuggingFaceChatProvider")
        return LocalHuggingFaceChatProvider()
    if settings.provider == "ollama":
        from app.providers.ollama_chat import OllamaChatProvider
        print("OllamaChatProvider")
        return OllamaChatProvider()
    raise RuntimeError("LLM_PROVIDER must be 'mock', 'openai', 'gemini_fallback', 'huggingface', 'hf_local', or 'ollama'")

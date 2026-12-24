"""Provider contracts: later model integrations implement the same small interface."""

from typing import Protocol


class ProviderError(RuntimeError):
    """A model-provider failure safe to translate into an API error response."""


class ChatProvider(Protocol):
    def answer(self, prompt: str) -> str:
        """Return a response for a prompt."""


class EmbeddingProvider(Protocol):
    dimensions: int

    def embed(self, text: str) -> list[float]:
        """Return a vector compatible with the provider's own document vectors."""

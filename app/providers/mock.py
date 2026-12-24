"""Deterministic provider for offline development and tests."""


class MockChatProvider:
    def answer(self, prompt: str) -> str:
        """Echo a stable, clearly labeled response; it is not pretending to be an LLM."""
        return f"[mock response] {prompt.strip()}"

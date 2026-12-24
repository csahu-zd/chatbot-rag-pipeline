from app.providers.mock import MockChatProvider


def test_mock_provider_is_deterministic_and_labeled() -> None:
    provider = MockChatProvider()

    assert provider.answer(" hello ") == "[mock response] hello"

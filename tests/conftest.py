"""Keep the default test suite offline even when the developer's .env selects hosted models."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory


os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["VECTOR_DB_BACKEND"] = "memory"
_test_data_dir = TemporaryDirectory(
    prefix="genai-learning-lab-tests-", ignore_cleanup_errors=True
)
os.environ["DATABASE_PATH"] = str(Path(_test_data_dir.name) / "lab.sqlite3")

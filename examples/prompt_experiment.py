"""Render two prompt versions on the same case without calling a model."""

from app.generation.prompts import compare_variants


if __name__ == "__main__":
    for name, prompt in compare_variants("What is chunk overlap?", "Overlap repeats boundary text.").items():
        print(f"--- {name} ---\n{prompt}\n")

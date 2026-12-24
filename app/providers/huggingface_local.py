"""Run a Hugging Face causal language model locally with Transformers."""

from __future__ import annotations

import os
from threading import Lock

from app.providers.base import ProviderError


class LocalHuggingFaceChatProvider:
    """CPU-capable local Transformers adapter; downloads model files from HF once."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("HF_LOCAL_CHAT_MODEL", "Qwen/Qwen3-1.7B")
        self._model = None
        self._tokenizer = None
        self._lock = Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model,
                    dtype=torch.float32,
                )
                self._model.eval()
            except Exception as exc:
                self._tokenizer = None
                self._model = None
                detail = " ".join(str(exc).split())
                token = os.getenv("HF_TOKEN", "")
                if token:
                    detail = detail.replace(token, "[redacted]")
                suffix = f": {detail[:300]}" if detail else ""
                raise ProviderError(
                    f"Could not load local Hugging Face model {self.model} "
                    f"({type(exc).__name__}){suffix}. Check the Transformers/PyTorch install "
                    "and internet access for the first model download."
                ) from exc

    def answer(self, prompt: str) -> str:
        self._load()
        try:
            messages = [{"role": "user", "content": prompt}]
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self._tokenizer(rendered, return_tensors="pt")
            with self._lock:
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=int(os.getenv("HF_LOCAL_MAX_NEW_TOKENS", "256")),
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            answer_tokens = output[0, inputs["input_ids"].shape[1] :]
            return self._tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"Local Hugging Face generation failed ({type(exc).__name__})."
            ) from exc

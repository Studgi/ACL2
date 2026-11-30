# src/llm/llm_client.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List

from openai import OpenAI

from config import ModelConfig


@dataclass
class LLMResponse:
    model_id: str
    answer: str
    error_banner: str | None     # Strictly "API connection error" on any failure
    latency_ms: float
    input_tokens: int
    output_tokens: int
    used_fallback: bool = False


def fallback_read_rows(rows: List[Dict[str, Any]], scope_note: str) -> str:
    """Deterministic fallback reading of retrieved results when the LLM API is unavailable."""
    if not rows:
        return f"The knowledge graph has no data for this question. ({scope_note})"
    lines = ["Direct reading from the knowledge graph:"]
    for i, row in enumerate(rows[:10], start=1):
        parts = [f"{k}: {v}" for k, v in row.items() if v is not None]
        lines.append(f"{i}. " + ", ".join(parts))
    if scope_note:
        lines.append(f"Scope: {scope_note}")
    return "\n".join(lines)


class LLMClient:
    """OpenAI-compatible wrapper supporting Groq, OpenRouter, HF, and Ollama."""

    def generate(
        self,
        model_cfg: ModelConfig,
        messages: List[Dict[str, str]],
        fallback_rows: List[Dict[str, Any]] | None = None,
        scope_note: str = "",
        temperature: float = 0.0,
        max_tokens: int = 350,
    ) -> LLMResponse:
        api_key = os.getenv(model_cfg.api_key_env, "").strip()
        if model_cfg.provider == "ollama":
            api_key = api_key or "ollama"

        t0 = time.perf_counter()
        if not api_key:
            return LLMResponse(
                model_id=model_cfg.model_id,
                answer=fallback_read_rows(fallback_rows or [], scope_note),
                error_banner="API connection error",
                latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                used_fallback=True,
            )

        try:
            client = OpenAI(api_key=api_key, base_url=model_cfg.base_url, timeout=20.0)
            completion = client.chat.completions.create(
                model=model_cfg.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            usage = completion.usage
            text = (completion.choices[0].message.content or "").strip()
            return LLMResponse(
                model_id=model_cfg.model_id,
                answer=text,
                error_banner=None,
                latency_ms=round(elapsed, 2),
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
                used_fallback=False,
            )
        except Exception:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                model_id=model_cfg.model_id,
                answer=fallback_read_rows(fallback_rows or [], scope_note),
                error_banner="API connection error",
                latency_ms=round(elapsed, 2),
                input_tokens=0,
                output_tokens=0,
                used_fallback=True,
            )
# config.py
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    display_name: str
    provider: str        # "groq" | "openrouter" | "ollama"
    base_url: str
    api_key_env: str     # Name of env var holding API key (never the key itself)


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str | None
    data_dir: Path
    log_path: Path
    models: Dict[str, ModelConfig] = field(default_factory=dict)


def _read_neo4j_config() -> dict[str, str]:
    """Read Neo4j credentials from environment or Milestone 2's config.txt."""
    cfg: dict[str, str] = {}
    config_file = ROOT_DIR / "config.txt"
    if config_file.exists():
        for line in config_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            cfg[key.strip().upper()] = val.strip()

    return {
        "URI": os.getenv("NEO4J_URI", cfg.get("URI", "bolt://localhost:7687")),
        "USERNAME": os.getenv("NEO4J_USERNAME", cfg.get("USERNAME", "neo4j")),
        "PASSWORD": os.getenv("NEO4J_PASSWORD", cfg.get("PASSWORD", "")),
        "DATABASE": os.getenv("NEO4J_DATABASE", cfg.get("DATABASE", "")),
    }


def load_settings() -> Settings:
    neo = _read_neo4j_config()

    # Mix of families & sizes (free tier via Groq/OpenRouter or local Ollama)
    models = {
        "llama-3.3-70b-versatile": ModelConfig(
            model_id="llama-3.3-70b-versatile",
            display_name="Llama 3.3 70B (Groq)",
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
        ),
        "llama-3.1-8b-instant": ModelConfig(
            model_id="llama-3.1-8b-instant",
            display_name="Llama 3.1 8B (Groq)",
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
        ),
        "qwen/qwen3-32b": ModelConfig(
            model_id="qwen/qwen3-32b",
            display_name="Qwen 3 32B (Groq)",
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
        ),
    }

    data_dir = ROOT_DIR / "data"
    if not (data_dir / "drivers.csv").exists():
        data_dir = ROOT_DIR

    return Settings(
        neo4j_uri=neo["URI"],
        neo4j_username=neo["USERNAME"],
        neo4j_password=neo["PASSWORD"],
        neo4j_database=neo["DATABASE"] or None,
        data_dir=data_dir,
        log_path=ROOT_DIR / "logs" / "chat_turns.jsonl",
        models=models,
    )
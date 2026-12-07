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
    config_file = next(
        (p for p in (ROOT_DIR / "config.txt", ROOT_DIR.parent / "config.txt") if p.exists()),
        None,
    )
    if config_file is not None:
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

    # Four models over three families and four sizes, all on Groq's free tier.
    # gpt-oss 120B vs 20B isolates SIZE within one family; gpt-oss-20b, Qwen 27B
    # and ALLaM 7B compare FAMILIES at broadly similar scale.
    _GROQ = ("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY")
    models = {
        "openai/gpt-oss-120b": ModelConfig(
            model_id="openai/gpt-oss-120b",
            display_name="GPT-OSS 120B (Groq)",
            provider=_GROQ[0], base_url=_GROQ[1], api_key_env=_GROQ[2],
        ),
        "openai/gpt-oss-20b": ModelConfig(
            model_id="openai/gpt-oss-20b",
            display_name="GPT-OSS 20B (Groq)",
            provider=_GROQ[0], base_url=_GROQ[1], api_key_env=_GROQ[2],
        ),
        "qwen/qwen3.8-27b": ModelConfig(
            model_id="qwen/qwen3.8-27b",
            display_name="Qwen 3.8 27B (Groq)",
            provider=_GROQ[0], base_url=_GROQ[1], api_key_env=_GROQ[2],
        ),
        "allam-2-7b": ModelConfig(
            model_id="allam-2-7b",
            display_name="ALLaM 2 7B (Groq)",
            provider=_GROQ[0], base_url=_GROQ[1], api_key_env=_GROQ[2],
        ),
    }

    # The Milestone 1 CSVs may sit beside this package or at the repository
    # root (where Milestone 2 keeps them).  Use the first location that has them.
    data_dir = ROOT_DIR
    for candidate in (ROOT_DIR / "data", ROOT_DIR, ROOT_DIR.parent / "data", ROOT_DIR.parent):
        if (candidate / "drivers.csv").exists():
            data_dir = candidate
            break

    return Settings(
        neo4j_uri=neo["URI"],
        neo4j_username=neo["USERNAME"],
        neo4j_password=neo["PASSWORD"],
        neo4j_database=neo["DATABASE"] or None,
        data_dir=data_dir,
        log_path=ROOT_DIR / "logs" / "chat_turns.jsonl",
        models=models,
    )
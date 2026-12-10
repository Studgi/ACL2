# f1-graph-rag/tests/test_live_groq.py
"""
Thorough automated verification for:
1. Secret hygiene (.env ignored by Git; no `gsk_` key in tracked files or logs)
2. Live Groq API health across all 4 models in config.py (with 429 retry/pacing)
3. Grounded QA correctness & faithfulness on sample KG rows
4. Non-causal prediction explainer check
5. Exact "API connection error" fallback when the key is missing (without touching .env)

Run from inside `f1-graph-rag/`:
    python tests/test_live_groq.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

# Model answers contain characters the Windows console's default cp1252 codepage
# cannot encode (GPT-OSS emits U+202F narrow no-break spaces), which otherwise
# crashes this script with UnicodeEncodeError before any check is reported.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover - non-standard stream
        pass

from config import load_settings
from src.llm.llm_client import LLMClient
from src.llm.prompts import build_grounded_qa_prompt, build_prediction_explainer_prompt


def check_secret_hygiene() -> None:
    print("[1/5] Checking secret & Git hygiene...")
    env_file = ROOT / ".env"
    assert env_file.exists(), f"Missing {env_file}. Create it locally with GROQ_API_KEY=gsk_..."

    # Verify .env is ignored by Git
    proc = subprocess.run(
        ["git", "check-ignore", "-q", str(env_file)],
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, "DANGER: f1-graph-rag/.env is NOT ignored by Git!"

    # Scan all Git-tracked files for any leaked Groq key prefix
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    leaks = []
    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in {".png", ".jpg", ".pdf", ".zip", ".joblib"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if re.search(r"\bgsk_[A-Za-z0-9]{16,}\b", text):
            leaks.append(rel)
    assert not leaks, f"DANGER: Found Groq API key pattern in tracked files: {leaks}"

    # Verify no key ever landed in JSONL logs
    log_file = ROOT / "logs" / "chat_turns.jsonl"
    if log_file.exists():
        assert not re.search(r"\bgsk_[A-Za-z0-9]{16,}\b", log_file.read_text(encoding="utf-8", errors="ignore")), (
            "DANGER: Found Groq API key pattern inside logs/chat_turns.jsonl!"
        )

    key = os.getenv("GROQ_API_KEY", "").strip()
    assert key.startswith("gsk_"), "GROQ_API_KEY did not load from .env or does not start with 'gsk_'."
    print(f"  OK — .env is git-ignored, key loaded (masked: {key[:6]}...{key[-4:]}), no leaks in tracked files.")


def call_with_retry(llm: LLMClient, mcfg, messages, fallback_rows=None, scope_note="", max_tokens=220):
    """Respect Groq free-tier rate limits (30 RPM / ~8K TPM) with polite backoff."""
    for attempt in range(1, 4):
        resp = llm.generate(
            mcfg,
            messages,
            fallback_rows=fallback_rows,
            scope_note=scope_note,
            max_tokens=max_tokens,
        )
        if not resp.used_fallback:
            return resp
        if attempt < 3:
            time.sleep(5.0 * attempt)
    return resp


def test_all_models_grounded_qa(settings, llm: LLMClient) -> None:
    print("\n[2/5] Testing Grounded QA across all configured models...")
    sample_rows = [
        {
            "driver": "Charles Leclerc",
            "starts": 22,
            "wins": 3,
            "podiums": 11,
            "total_points": 291.0,
            "from_year": 2022,
            "to_year": 2022,
        }
    ]
    scope = "Grand Prix race results only (excludes sprint points)."
    msgs = build_grounded_qa_prompt(
        question="How many podiums did Leclerc get in 2022?",
        intent="driver_performance",
        entities={"driver": {"full_name": "Charles Leclerc"}, "season": 2022},
        rows=sample_rows,
        scope_note=scope,
        few_shot=False,
    )

    for mid, mcfg in settings.models.items():
        resp = call_with_retry(llm, mcfg, msgs, fallback_rows=sample_rows, scope_note=scope)
        assert resp.error_banner is None, f"Model {mid} failed: {resp.error_banner} | {resp.answer}"
        assert "11" in resp.answer, f"Model {mid} missed exact podium count (11): {resp.answer}"
        assert resp.latency_ms > 0 and resp.input_tokens > 0 and resp.output_tokens > 0, (
            f"Model {mid} returned empty telemetry."
        )
        print(
            f"  OK — {mid:<22} | {resp.latency_ms:6.0f} ms | "
            f"in={resp.input_tokens:3d}, out={resp.output_tokens:3d} | preview: {resp.answer[:75]}..."
        )
        time.sleep(2.5)


def test_empty_result_refusal(settings, llm: LLMClient) -> None:
    print("\n[3/5] Testing empty-result grounding (no hallucinated numbers)...")
    scope = "Pit stop timing records (2011-2024)."
    msgs = build_grounded_qa_prompt(
        question="What was the fastest pit stop at the 1998 Monaco Grand Prix?",
        intent="pit_stops_strategy",
        entities={"race_name": "Monaco Grand Prix", "season": 1998},
        rows=[],
        scope_note=scope,
        few_shot=False,
    )
    default_id = "qwen/qwen3.8-27b" if "qwen/qwen3.8-27b" in settings.models else next(iter(settings.models))
    resp = call_with_retry(llm, settings.models[default_id], msgs, fallback_rows=[], scope_note=scope)
    assert resp.error_banner is None, f"Empty-result test call failed on {default_id}."
    assert re.search(
        r"\b(no|not|does not|doesn['’]t|can['’]t|cannot|empty|excludes?|missing|unavailable)\b",
        resp.answer,
        re.I,
    ), (
        f"Model may have hallucinated on empty rows: {resp.answer}"
    )
    print(f"  OK — {default_id} cleanly refused empty rows: {resp.answer[:90]}...")
    time.sleep(2.5)


def test_non_causal_prediction_explainer(settings, llm: LLMClient) -> None:
    print("\n[4/5] Testing non-causal prediction explanation...")
    msgs = build_prediction_explainer_prompt(
        driver_name="Max Verstappen",
        race_label="2023 Bahrain Grand Prix",
        probability=0.953,
        threshold=0.809,
        predicted_podium=True,
        feature_values={"grid_position": 1, "qualifying_position": 1, "driver_form_podium_rate": 0.8},
        top_positive_shap=[
            {"feature": "grid_position", "shap_contribution": 1.82, "raw_value": 1},
            {"feature": "driver_form_podium_rate", "shap_contribution": 0.64, "raw_value": 0.8},
        ],
        top_negative_shap=[
            {"feature": "round", "shap_contribution": -0.09, "raw_value": 1},
        ],
        global_shap_summary=["grid_position (mean |SHAP| = 1.12)", "qualifying_position (mean |SHAP| = 0.85)"],
        prerace_kg_facts={"driver_circuit_history": {"prior_starts_at_circuit": 8, "prior_wins_at_circuit": 0}},
    )
    default_id = "qwen/qwen3.8-27b" if "qwen/qwen3.8-27b" in settings.models else next(iter(settings.models))
    resp = call_with_retry(llm, settings.models[default_id], msgs, max_tokens=320)
    assert resp.error_banner is None, f"Explainer call failed on {default_id}."
    causal_hit = re.search(r"\b(caused|causes|guarantees|guaranteed|forces|made him)\b", resp.answer, re.I)
    assert not causal_hit, f"Causal wording detected ('{causal_hit.group(0)}'): {resp.answer}"
    print(f"  OK — {default_id} generated non-causal explanation ({resp.output_tokens} out tokens).")


def test_defaults_not_stated_as_facts(settings, llm: LLMClient) -> None:
    """Section 4.c: a defaulted value must never be reported as a fact about the race.

    Four of six features here are placeholders, including a constructor podium rate of
    0.0 and a driver form of 0.0 -- the values most likely to be turned into a confident
    false claim such as "his team has not scored a podium this season".
    """
    print("\n[5/6] Testing that default placeholders are not stated as facts...")
    defaulted = {
        "constructor_form_podium_rate",
        "driver_form_podium_rate",
        "driver_standing_points",
        "constructor_standing_points",
    }
    msgs = build_prediction_explainer_prompt(
        driver_name="Oscar Piastri",
        race_label="2026 Hypothetical Grand Prix",
        probability=0.244,
        threshold=0.809,
        predicted_podium=False,
        feature_values={
            "grid_position": 6,
            "qualifying_position": 6,
            "constructor_form_podium_rate": 0.0,
            "driver_form_podium_rate": 0.0,
            "driver_standing_points": 0.0,
            "constructor_standing_points": 0.0,
        },
        top_positive_shap=[{"feature": "grid_position", "shap_contribution": 0.21, "raw_value": 6}],
        top_negative_shap=[
            {"feature": "constructor_form_podium_rate", "shap_contribution": -0.44, "raw_value": 0.0},
            {"feature": "driver_form_podium_rate", "shap_contribution": -0.31, "raw_value": 0.0},
        ],
        global_shap_summary=["grid_position (mean |SHAP| = 1.224)"],
        prerace_kg_facts={},
        defaulted_features=defaulted,
    )
    assert "DEFAULT PLACEHOLDER" in msgs[1]["content"], "Placeholders must be labelled in the data."

    default_id = "qwen/qwen3.8-27b" if "qwen/qwen3.8-27b" in settings.models else next(iter(settings.models))
    resp = call_with_retry(llm, settings.models[default_id], msgs, max_tokens=360)
    assert resp.error_banner is None, f"Explainer call failed on {default_id}."

    # Claims that would only be true if a placeholder were a real figure.
    false_claim = re.search(
        r"\b(has|have|has not|hasn't|scored|earned)\b[^.]{0,60}\b(no|zero|0)\b[^.]{0,40}"
        r"\b(podium|podiums|points)\b(?![^.]{0,40}(placeholder|default|assum|not (known|supplied|provided)))",
        resp.answer,
        re.I,
    )
    assert not false_claim, (
        f"A default placeholder was stated as fact ('{false_claim.group(0)}'): {resp.answer}"
    )
    hedged = re.search(r"\b(placeholder|default|assumed|not (known|supplied|provided))\b", resp.answer, re.I)
    print(f"  OK — {default_id} did not assert placeholders as facts "
          f"(hedging language present: {bool(hedged)}).")


def test_api_connection_error_fallback(settings, llm: LLMClient) -> None:
    print("\n[6/6] Testing exact 'API connection error' fallback (in-memory only)...")
    saved_key = os.environ.pop("GROQ_API_KEY", None)
    try:
        mcfg = next(iter(settings.models.values()))
        sample_rows = [{"driver": "Lewis Hamilton", "wins": 6, "circuit": "Silverstone Circuit"}]
        resp = llm.generate(
            mcfg,
            [{"role": "user", "content": "test"}],
            fallback_rows=sample_rows,
            scope_note="Test scope",
        )
        assert resp.error_banner == "API connection error", f"Unexpected banner: {resp.error_banner}"
        assert resp.used_fallback is True
        assert "Lewis Hamilton" in resp.answer and "6" in resp.answer
        print("  OK — Missing key triggers strictly 'API connection error' + factual row reading.")
    finally:
        if saved_key is not None:
            os.environ["GROQ_API_KEY"] = saved_key


def main() -> None:
    settings = load_settings()
    check_secret_hygiene()
    llm = LLMClient()
    test_all_models_grounded_qa(settings, llm)
    test_empty_result_refusal(settings, llm)
    test_non_causal_prediction_explainer(settings, llm)
    test_defaults_not_stated_as_facts(settings, llm)
    test_api_connection_error_fallback(settings, llm)
    print("\nALL LIVE GROQ & SECURITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
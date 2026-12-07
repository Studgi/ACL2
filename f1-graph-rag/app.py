# app.py
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from config import load_settings
from src.graph.cypher_templates import fetch_strictly_prerace_context, select_and_run_template
from src.graph.neo4j_client import Neo4jClient
from src.llm.llm_client import LLMClient, LLMResponse
from src.llm.prompts import (
    PREDICTION_FALLBACK_SCOPE_NOTE,
    build_grounded_qa_prompt,
    build_prediction_explainer_prompt,
    build_prediction_fallback_rows,
)
from src.nlu.entity_extractor import EntityExtractor
from src.nlu.intent_classifiers import EmbeddingIntentClassifier, RuleBasedIntentClassifier
from src.pipeline.logger import log_turn
from src.pipeline.session_manager import SessionCache
from src.pipeline.subgraph_view import render_retrieval_trace
from src.prediction.feature_builder import FEATURE_GROUPS, FEATURE_SPECS, FEATURES, validate_manual_features
from src.prediction.podium_model import SavedPodiumPredictor, compute_xai_consensus

st.set_page_config(page_title="F1 GRAPH-RAG // TELEMETRY SYSTEM", page_icon="■", layout="wide")

MILESTONE2_EXPECTED_NODES = 51113
MILESTONE2_EXPECTED_RELS = 163510
MILESTONE2_EXPECTED_LABELS = {
    "Circuit", "Constructor", "Driver", "PitStop", "Qualifying", "Race", "Result", "Season", "Status"
}

DEMO_SCENARIOS: List[Tuple[str, str]] = [
    ("01 // Multi-Hop Circuit", "How many wins did Lewis Hamilton have at Silverstone before 2020?"),
    ("02 // Follow-Up Turn", "And in 2020?"),
    ("03 // Ambiguous Surname", "How many wins did Schumacher have in 2004?"),
    ("04 // Out-of-Scope Refusal", "What is Max Verstappen's annual salary?"),
    ("05 // Chat -> Prediction", "Predict Lando Norris at the 2024 Miami Grand Prix"),
]

PREDICTION_PRESETS: Dict[str, Tuple[str, str, int] | None] = {
    "Blank Manual Form": None,
    "Verstappen — 2023 Bahrain GP": ("Max Verstappen", "Bahrain Grand Prix", 2023),
    "Norris — 2024 Miami GP": ("Lando Norris", "Miami Grand Prix", 2024),
    "Leclerc — 2022 Monaco GP": ("Charles Leclerc", "Monaco Grand Prix", 2022),
    "Sargeant — 2023 Bahrain GP": ("Logan Sargeant", "Bahrain Grand Prix", 2023),
}

# ---------------------------------------------------------------------------
# Retro Swiss-Technical / Vintage Telemetry Global CSS
# ---------------------------------------------------------------------------
RETRO_TELEMETRY_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --paper: #F7F7F5;
    --card: #FFFFFF;
    --ink: #181818;
    --graphite: #5C5C5C;
    --muted: #E6E6E2;
    --steel: #5E7291;
    --rust: #B04A3A;
}

html, body, [class*="css"], .stApp {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
    font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

code, pre, .stCode, .stCodeBlock, .telemetry-mono {
    font-family: 'IBM Plex Mono', Consolas, monospace !important;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.015em;
}

/* Masthead banner */
.retro-masthead {
    background-color: var(--ink);
    color: #FFFFFF;
    border: 2px solid var(--ink);
    box-shadow: 4px 4px 0px #5C5C5C;
    padding: 14px 18px;
    margin-bottom: 18px;
}
.retro-masthead-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #FFFFFF;
    text-transform: uppercase;
}
.retro-masthead-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-style: italic;
    color: #D6D6D0;
    margin-top: 4px;
}

/* Inverted section headers */
.retro-section-bar {
    background-color: var(--ink);
    color: #FFFFFF;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.80rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 6px 10px;
    margin: 12px 0 8px 0;
    border: 2px solid var(--ink);
}

/* Sharp rectangular cards & containers */
div[data-testid="stMetric"] {
    background-color: var(--card) !important;
    border: 2px solid var(--ink) !important;
    border-radius: 0px !important;
    box-shadow: 3px 3px 0px var(--ink) !important;
    padding: 12px 14px !important;
}
div[data-testid="stMetricLabel"] {
    font-family: 'IBM Plex Mono', monospace !important;
    text-transform: uppercase !important;
    font-size: 0.74rem !important;
    color: var(--graphite) !important;
    letter-spacing: 0.05em !important;
}
div[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 700 !important;
    color: var(--ink) !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #EEEEEC !important;
    border-right: 2px solid var(--ink) !important;
}

/* Buttons: sharp corners + hard offset shadow */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 0px !important;
    border: 2px solid var(--ink) !important;
    box-shadow: 3px 3px 0px var(--ink) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    transition: transform 0.06s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translate(-1px, -1px);
}
.stFormSubmitButton > button[kind="primary"] {
    background-color: var(--ink) !important;
    color: #FFFFFF !important;
}

/* Chat message frames */
div[data-testid="stChatMessage"] {
    background-color: var(--card) !important;
    border: 2px solid var(--ink) !important;
    border-radius: 0px !important;
    box-shadow: 3px 3px 0px var(--ink) !important;
    padding: 12px 16px !important;
    margin-bottom: 12px !important;
}

/* Expanders, inputs, selectboxes, alerts */
details, div[data-testid="stExpander"] {
    border-radius: 0px !important;
    border: 2px solid var(--ink) !important;
    background-color: var(--card) !important;
}
.stTextInput input, div[data-baseweb="select"] > div {
    border-radius: 0px !important;
    border: 1.5px solid var(--ink) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    background-color: var(--card) !important;
    color: var(--ink) !important;
}
div[data-testid="stAlert"] {
    border-radius: 0px !important;
    border: 2px solid var(--ink) !important;
}

/* Model comparison & telemetry strips */
.retro-model-header {
    background-color: var(--ink);
    color: #FFFFFF;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 5px 10px;
    border: 2px solid var(--ink);
    margin-bottom: 8px;
}
.retro-telemetry-strip {
    background-color: var(--paper);
    border: 1.5px solid var(--ink);
    padding: 5px 8px;
    margin-top: 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: var(--graphite);
}
.retro-agreement-bar {
    background-color: var(--card);
    border: 2px solid var(--ink);
    box-shadow: 3px 3px 0px var(--ink);
    padding: 8px 12px;
    margin: 10px 0 12px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
}
.retro-tag-ok {
    background-color: var(--steel);
    color: #FFFFFF;
    padding: 2px 6px;
    font-weight: 700;
}
.retro-tag-warn {
    background-color: var(--rust);
    color: #FFFFFF;
    padding: 2px 6px;
    font-weight: 700;
}
.retro-tag-muted {
    background-color: var(--graphite);
    color: #FFFFFF;
    padding: 2px 6px;
    font-weight: 700;
}
.retro-audit-card {
    background-color: var(--card);
    border: 2px solid var(--ink);
    box-shadow: 3px 3px 0px var(--ink);
    padding: 12px 14px;
    margin-top: 12px;
}
.retro-audit-stamp {
    background-color: var(--ink);
    color: #FFFFFF;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.73rem;
    padding: 5px 8px;
    margin-bottom: 8px;
}
.retro-consensus-badge {
    background-color: var(--card);
    border: 2px solid var(--ink);
    border-left: 6px solid var(--steel);
    padding: 8px 10px;
    margin: 8px 0 12px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
}
</style>
"""

st.markdown(RETRO_TELEMETRY_CSS, unsafe_allow_html=True)


def _norm_num(token: str) -> str:
    try:
        val = float(token)
        return str(int(val)) if val.is_integer() else str(val)
    except ValueError:
        return token


def _extract_core_numbers(answer: str, rows: List[Dict[str, Any]], question: str) -> set[str]:
    """Return normalized numeric values from `answer` that overlap retrieved Neo4j rows."""
    q_nums = {_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", question)}
    gold_parts = [str(v) for r in rows for v in r.values() if v is not None]
    gold_nums = {_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(gold_parts))}
    ans_nums = {_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", answer)}
    return (ans_nums & gold_nums) - (q_nums - gold_nums)


def _grounded_numbers_status(answer: str, rows: List[Dict[str, Any]], question: str) -> Tuple[bool, List[str]]:
    """Deterministic check comparing answer digits against retrieved rows + question digits."""
    if not rows:
        return True, []
    q_nums = {_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", question)}
    gold_parts = [str(v) for r in rows for v in r.values() if v is not None]
    gold_nums = {_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(gold_parts))}
    ans_nums = [_norm_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", answer)]
    extra = sorted({n for n in ans_nums if n not in gold_nums and n not in q_nums and n not in {"1", "2", "3"}})
    return (len(extra) == 0), extra


def _grounding_label(resp: LLMResponse, rows: List[Dict[str, Any]], question: str) -> Tuple[str, str]:
    if resp.used_fallback or resp.error_banner:
        return "FALLBACK", "retro-tag-muted"
    ok, _ = _grounded_numbers_status(resp.answer, rows, question)
    return ("GROUNDED", "retro-tag-ok") if ok else ("CHECK NUMBERS", "retro-tag-warn")


def _render_agreement_strip(
    resp_a: LLMResponse,
    resp_b: LLMResponse,
    rows: List[Dict[str, Any]],
    question: str,
) -> None:
    short_a = resp_a.model_id.split("/")[-1]
    short_b = resp_b.model_id.split("/")[-1]

    if resp_a.latency_ms == 0.0 and resp_b.latency_ms == 0.0:
        faster_str = "DETERMINISTIC (0 ms)"
    elif resp_a.latency_ms <= resp_b.latency_ms:
        delta_ms = resp_b.latency_ms - resp_a.latency_ms
        faster_str = f"{short_a} (−{delta_ms:.0f} ms)"
    else:
        delta_ms = resp_a.latency_ms - resp_b.latency_ms
        faster_str = f"{short_b} (−{delta_ms:.0f} ms)"

    tok_str = f"{short_a}: {resp_a.output_tokens} out vs {short_b}: {resp_b.output_tokens} out"

    if not rows:
        agree_html = "<span class='retro-tag-ok'>AGREE (0 ROWS)</span>"
    else:
        nums_a = _extract_core_numbers(resp_a.answer, rows, question)
        nums_b = _extract_core_numbers(resp_b.answer, rows, question)
        if nums_a == nums_b and (nums_a or not any(re.search(r"\d", str(v)) for r in rows for v in r.values() if v is not None)):
            agree_html = "<span class='retro-tag-ok'>NUMERIC MATCH</span>"
        elif nums_a & nums_b:
            agree_html = "<span class='retro-tag-muted'>PARTIAL MATCH</span>"
        else:
            agree_html = "<span class='retro-tag-warn'>NUMERIC DIFF</span>"

    lbl_a, cls_a = _grounding_label(resp_a, rows, question)
    lbl_b, cls_b = _grounding_label(resp_b, rows, question)

    st.markdown(
        f"<div class='retro-agreement-bar'>"
        f"<span><strong>FASTER:</strong> {html.escape(faster_str)}</span>"
        f"<span><strong>TOKENS:</strong> {html.escape(tok_str)}</span>"
        f"<span><strong>AGREEMENT:</strong> {agree_html}</span>"
        f"<span><strong>A ({html.escape(short_a)}):</strong> <span class='{cls_a}'>{lbl_a}</span></span>"
        f"<span><strong>B ({html.escape(short_b)}):</strong> <span class='{cls_b}'>{lbl_b}</span></span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _read_recent_logs(log_path: Path, limit: int = 5) -> Tuple[List[Dict[str, Any]], str]:
    if not log_path.exists():
        return [], ""
    try:
        raw_text = log_path.read_text(encoding="utf-8")
    except OSError:
        return [], ""
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    tail: List[Dict[str, Any]] = []
    for ln in lines[-limit:]:
        try:
            tail.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return list(reversed(tail)), raw_text


@st.cache_resource
def init_services():
    settings = load_settings()
    neo = Neo4jClient(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )
    extractor = EntityExtractor(settings.data_dir)
    neural_clf = EmbeddingIntentClassifier()
    rule_clf = RuleBasedIntentClassifier()
    llm = LLMClient()
    predictor = SavedPodiumPredictor(Path("artifacts/m1_podium_bundle.joblib"), settings.data_dir)
    schema_status = neo.get_schema_counts()
    return settings, neo, extractor, neural_clf, rule_clf, llm, predictor, schema_status


settings, neo, extractor, neural_clf, rule_clf, llm, predictor, schema_status = init_services()

# Initialize session state
if "active_view" not in st.session_state:
    st.session_state.active_view = "Chat Assistant"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "session_cache" not in st.session_state:
    st.session_state.session_cache = SessionCache()
if "queued_chat_input" not in st.session_state:
    st.session_state.queued_chat_input = None
if "pred_form_version" not in st.session_state:
    st.session_state.pred_form_version = 0
if "pred_form_values" not in st.session_state:
    vals, defaulted, meta = predictor.lookup_driver_race(driver_id=None)
    st.session_state.pred_form_values = vals
    st.session_state.pred_defaulted = defaulted
    st.session_state.pred_meta = meta
if "pred_output" not in st.session_state:
    st.session_state.pred_output = None
if "pred_prev_prob" not in st.session_state:
    st.session_state.pred_prev_prob = None
if "pred_prerace_facts" not in st.session_state:
    st.session_state.pred_prerace_facts = {}
if "pred_llm_text" not in st.session_state:
    st.session_state.pred_llm_text = None
if "pred_llm_error" not in st.session_state:
    st.session_state.pred_llm_error = None

cache: SessionCache = st.session_state.session_cache

# ---------------------------------------------------------------------------
# Top Vintage Telemetry Masthead Bar
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="retro-masthead">
        <div class="retro-masthead-title">F1 GRAPH-RAG // SYMBOLIC + STATISTICAL TELEMETRY SYSTEM</div>
        <div class="retro-masthead-sub">
            Milestone 2 Neo4j Knowledge Graph (1950–2024) · Milestone 1 Saved Podium Classifier (τ = 0.809) · Grounded LLM Prose Layer
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar: Navigation, Model Settings, Demo Buttons, Cache, Schema & Logs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='retro-section-bar'>00 // SYSTEM CONSOLE</div>", unsafe_allow_html=True)
    view_choice = st.radio(
        "Active View",
        ["Chat Assistant", "Podium Prediction"],
        index=0 if st.session_state.active_view == "Chat Assistant" else 1,
    )
    st.session_state.active_view = view_choice

    st.markdown("<div class='retro-section-bar'>01 // LLM COMPARISON</div>", unsafe_allow_html=True)
    model_ids = list(settings.models.keys())
    default_model_a_idx = model_ids.index("qwen/qwen3.8-27b") if "qwen/qwen3.8-27b" in model_ids else 0
    if "openai/gpt-oss-120b" in model_ids and model_ids.index("openai/gpt-oss-120b") != default_model_a_idx:
        default_model_b_idx = model_ids.index("openai/gpt-oss-120b")
    else:
        default_model_b_idx = next((i for i in range(len(model_ids)) if i != default_model_a_idx), 0)
    model_a_id = st.selectbox("Model A (Left Column)", model_ids, index=default_model_a_idx)
    model_b_id = st.selectbox("Model B (Right Column)", model_ids, index=default_model_b_idx)
    prompt_options = ["Zero-Shot", "Few-Shot"]
    prompt_style = st.radio(
        "QA Prompt Style",
        prompt_options,
        index=prompt_options.index("Zero-Shot"),
        horizontal=True,
    )
    classifier_options = ["Rule-Based", "Neural Embeddings"]
    classifier_choice = st.radio(
        "Intent Classifier",
        classifier_options,
        index=classifier_options.index("Rule-Based"),
        horizontal=True,
    )

    st.markdown("<div class='retro-section-bar'>02 // DEMO SCENARIOS</div>", unsafe_allow_html=True)
    for btn_label, demo_prompt in DEMO_SCENARIOS:
        if st.button(btn_label, use_container_width=True, key=f"demo_{btn_label}"):
            st.session_state.active_view = "Chat Assistant"
            st.session_state.queued_chat_input = demo_prompt
            st.rerun()

    st.markdown("<div class='retro-section-bar'>03 // SESSION CACHE</div>", unsafe_allow_html=True)
    st.caption("Persists across follow-ups; out-of-scope turns preserve cache.")
    cache_view = cache.display_dict()
    st.table(pd.DataFrame(list(cache_view.items()), columns=["Slot", "Cached Value"]))
    if st.button("Reset Session & Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.session_cache = SessionCache()
        st.rerun()

    st.markdown("<div class='retro-section-bar'>04 // SCHEMA & LOGS</div>", unsafe_allow_html=True)
    if schema_status.get("online"):
        n_cnt = schema_status["nodes"]
        r_cnt = schema_status["relationships"]
        labels_set = set(schema_status.get("labels", []))
        intact = (
            n_cnt == MILESTONE2_EXPECTED_NODES
            and r_cnt == MILESTONE2_EXPECTED_RELS
            and MILESTONE2_EXPECTED_LABELS.issubset(labels_set)
        )
        badge = "M2 SCHEMA INTACT" if intact else f"{len(labels_set)} LABELS"
        st.markdown(
            f"<div class='retro-telemetry-strip'><strong>NEO4J ONLINE</strong><br>"
            f"{n_cnt:,} nodes · {r_cnt:,} rels<br><span class='retro-tag-ok'>{badge}</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='retro-telemetry-strip'><strong>NEO4J OFFLINE</strong><br>"
            "<span class='retro-tag-muted'>SCHEMA CHECK UNAVAILABLE</span></div>",
            unsafe_allow_html=True,
        )

    recent_logs, raw_log_text = _read_recent_logs(settings.log_path, limit=5)
    with st.expander(f"TURN LOGS (LAST {len(recent_logs)})", expanded=False):
        if recent_logs:
            summary_rows = [
                {
                    "View": rec.get("view", ""),
                    "Intent/Driver": rec.get("intent") or rec.get("driver") or "",
                    "Model": rec.get("model", ""),
                    "Latency (ms)": rec.get("latency_ms", ""),
                }
                for rec in recent_logs
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
            st.download_button(
                "Download chat_turns.jsonl",
                data=raw_log_text,
                file_name="chat_turns.jsonl",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.caption("No turns logged yet.")


# ---------------------------------------------------------------------------
# Helpers: Prediction Pre-Fill & Grounded KG Turn Execution
# ---------------------------------------------------------------------------
def _prefill_prediction_view(active_entities: dict, pre_race_overrides: dict | None = None) -> None:
    """Pre-fill View 2 from chat entities, bump form version so widgets refresh, and switch view."""
    drv = active_entities.get("driver", {})
    circ = active_entities.get("circuit", {})
    vals, defaulted, meta = predictor.lookup_driver_race(
        driver_id=drv.get("driverId"),
        race_name=active_entities.get("race_name"),
        season=active_entities.get("season"),
        circuit_id=circ.get("circuitId"),
        chat_overrides=pre_race_overrides,
    )
    if meta.get("driverId") is None and drv.get("driverId") is not None:
        meta["driverId"] = drv.get("driverId")
    st.session_state.pred_form_values = vals
    st.session_state.pred_defaulted = defaulted
    st.session_state.pred_meta = meta
    st.session_state.pred_form_version += 1
    st.session_state.pred_output = None
    st.session_state.pred_prev_prob = None
    st.session_state.pred_prerace_facts = {}
    st.session_state.pred_llm_text = None
    st.session_state.pred_llm_error = None
    st.session_state.active_view = "Podium Prediction"


def _render_model_telemetry(resp: LLMResponse, rows: List[Dict[str, Any]], question: str, mode: str) -> None:
    is_grounded, extra = _grounded_numbers_status(resp.answer, rows, question)
    ground_str = "GROUNDED DIGITS" if is_grounded else f"UNMATCHED: {', '.join(extra[:4])}"
    st.markdown(
        f"<div class='retro-telemetry-strip'>"
        f"LATENCY: <strong>{resp.latency_ms:.0f} ms</strong> · "
        f"TOKENS: <strong>{resp.input_tokens}/{resp.output_tokens}</strong> · "
        f"MODE: <strong>{html.escape(mode.upper())}</strong> · "
        f"{html.escape(ground_str)}"
        f"</div>",
        unsafe_allow_html=True,
    )


def run_kg_turn(user_msg: str, intent: str, active_entities: dict) -> dict:
    trace = select_and_run_template(neo, intent, user_msg, active_entities)
    llm_skipped = False

    # Section 2.b: Empty Cypher result -> deterministic refusal without calling the LLM
    if not trace.rows:
        llm_skipped = True
        no_data_msg = "The knowledge graph has no data for that question."
        if trace.scope_note:
            no_data_msg = f"{no_data_msg} ({trace.scope_note})"
        resp_a = LLMResponse(
            model_id=settings.models[model_a_id].model_id,
            answer=no_data_msg,
            error_banner=None,
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            used_fallback=False,
        )
        resp_b = LLMResponse(
            model_id=settings.models[model_b_id].model_id,
            answer=no_data_msg,
            error_banner=None,
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            used_fallback=False,
        )
        messages = None
    else:
        few_shot = prompt_style == "Few-Shot"
        messages = build_grounded_qa_prompt(
            question=user_msg,
            intent=intent,
            entities=active_entities,
            rows=trace.rows,
            scope_note=trace.scope_note,
            few_shot=few_shot,
        )
        resp_a = llm.generate(settings.models[model_a_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note)
        resp_b = llm.generate(settings.models[model_b_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note)

    for resp in (resp_a, resp_b):
        log_turn(
            settings.log_path,
            {
                "view": "chat",
                "user_message": user_msg,
                "intent": intent,
                "entities": active_entities,
                "template": trace.template_name,
                "cypher": trace.cypher,
                "params": trace.params,
                "retrieved_rows": trace.rows,
                "prompt": messages,
                "answer": resp.answer,
                "model": resp.model_id,
                "error_banner": resp.error_banner,
                "latency_ms": resp.latency_ms,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
            },
        )

    return {
        "role": "assistant",
        "type": "in_domain",
        "question": user_msg,
        "prompt_style": prompt_style,
        "intent": intent,
        "entities": active_entities,
        "trace": trace,
        "resp_a": resp_a,
        "resp_b": resp_b,
        "llm_skipped": llm_skipped,
    }


# ===========================================================================
# VIEW 1: GROUNDED GRAPH-RAG CHAT VIEW
# ===========================================================================
if st.session_state.active_view == "Chat Assistant":
    st.markdown("<div class='retro-section-bar'>VIEW 01 // GROUNDED KNOWLEDGE GRAPH ASSISTANT</div>", unsafe_allow_html=True)
    st.caption(
        "Strictly grounded in the unchanged Milestone 2 Neo4j Knowledge Graph (1950–2024). "
        "Ask multi-hop F1 questions, follow up with 'And in 2020?', or request a pre-race podium prediction."
    )

    # Render full conversation history in the same thread
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            elif msg["type"] == "clarification":
                st.warning(msg["content"])
            elif msg["type"] == "out_of_scope":
                # Section 5.4: Out-of-domain refusal with NO retrieval trace
                st.info(msg["content"])
            elif msg["type"] == "in_domain":
                col_a, col_b = st.columns(2)
                turn_q = msg.get("question", "")
                turn_mode = msg.get("prompt_style", prompt_style)
                with col_a:
                    st.markdown(
                        f"<div class='retro-model-header'>MODEL A // {html.escape(msg['resp_a'].model_id)}</div>",
                        unsafe_allow_html=True,
                    )
                    if msg["resp_a"].error_banner:
                        st.error(msg["resp_a"].error_banner)
                    st.write(msg["resp_a"].answer)
                    _render_model_telemetry(msg["resp_a"], msg["trace"].rows, turn_q, turn_mode)
                with col_b:
                    st.markdown(
                        f"<div class='retro-model-header'>MODEL B // {html.escape(msg['resp_b'].model_id)}</div>",
                        unsafe_allow_html=True,
                    )
                    if msg["resp_b"].error_banner:
                        st.error(msg["resp_b"].error_banner)
                    st.write(msg["resp_b"].answer)
                    _render_model_telemetry(msg["resp_b"], msg["trace"].rows, turn_q, turn_mode)

                _render_agreement_strip(msg["resp_a"], msg["resp_b"], msg["trace"].rows, turn_q)

                render_retrieval_trace(
                    msg["trace"],
                    msg["intent"],
                    msg["entities"],
                    model_a_id=msg["resp_a"].model_id,
                    model_b_id=msg["resp_b"].model_id,
                    llm_skipped=msg.get("llm_skipped", False),
                )

    typed_input = st.chat_input("Ask about F1 drivers, teams, circuits, pit stops, or 'Predict Norris at the 2024 Miami Grand Prix'...")
    queued_input = st.session_state.queued_chat_input
    if queued_input:
        st.session_state.queued_chat_input = None
    user_input = typed_input or queued_input

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Step A: Check if user is answering an earlier ambiguity clarification
        resolved = cache.try_resolve_clarification(user_input)
        if resolved:
            if resolved.get("needs_more_clarification"):
                next_slot = resolved["slot"]
                next_names = ", ".join(
                    c.get("full_name") or c.get("circuit_name", "") for c in resolved["candidates"][:8]
                )
                clarify_msg = f"Multiple matches found for **{next_slot}**: {next_names}. Which specific one did you mean?"
                st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
                st.rerun()
            missing_prompt = cache.check_missing_entities(resolved["intent"], resolved["entities"])
            if missing_prompt:
                st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": missing_prompt})
                st.rerun()
            if resolved["intent"] == "podium_prediction":
                _prefill_prediction_view(resolved["entities"], resolved.get("pre_race_overrides"))
                st.rerun()
            turn_record = run_kg_turn(resolved["question"], resolved["intent"], resolved["entities"])
            st.session_state.chat_history.append(turn_record)
            st.rerun()

        # Step B: Entity Extraction + Intent Classification
        extraction = extractor.extract(user_input)
        clf = neural_clf if classifier_choice == "Neural Embeddings" else rule_clf
        intent_res = clf.classify(user_input, cached_intent=cache.last_intent, extracted_entities=extraction.entities)

        # Step C: Handle uncertain intent (ask user to rephrase rather than guessing)
        if intent_res.needs_rephrase:
            clarify_msg = (
                "I'm not completely sure which type of Formula 1 question you're asking. "
                "Could you rephrase it (for example, asking about driver stats, constructor reliability, "
                "head-to-head results, qualifying, pit stops, or a podium prediction)?"
            )
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
            st.rerun()

        # Step D: Out-of-scope refusal (cache preserved, NO retrieval trace)
        if intent_res.intent == "out_of_scope":
            refusal = "I do not have the knowledge in the Formula 1 Knowledge Graph to answer that question."
            log_turn(
                settings.log_path,
                {
                    "view": "chat",
                    "user_message": user_input,
                    "intent": "out_of_scope",
                    "entities": cache.entities,
                    "template": None,
                    "cypher": None,
                    "params": None,
                    "retrieved_rows": [],
                    "prompt": None,
                    "answer": refusal,
                    "model": "none",
                    "latency_ms": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
            )
            st.session_state.chat_history.append({"role": "assistant", "type": "out_of_scope", "content": refusal})
            st.rerun()

        # Step E: Ambiguous surname / circuit -> ask user instead of guessing
        if extraction.ambiguities:
            slot, cands = next(iter(extraction.ambiguities.items()))
            names = ", ".join(c.get("full_name") or c.get("circuit_name", "") for c in cands[:8])
            cache.set_pending_ambiguity(
                slot=slot,
                candidates=cands,
                intent=intent_res.intent,
                original_question=user_input,
                extraction=extraction,
                is_followup=intent_res.is_followup,
            )
            clarify_msg = f"Multiple matches found for **{slot}**: {names}. Which specific one did you mean?"
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
            st.rerun()

        # Step F: Merge entities with session cache
        active_entities = cache.update_from_turn(
            intent_res.intent,
            extraction,
            intent_res.is_followup,
            user_text=user_input,
        )

        # Step G: Check missing required entities
        missing_prompt = cache.check_missing_entities(intent_res.intent, active_entities)
        if missing_prompt:
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": missing_prompt})
            st.rerun()

        # Step H: Route podium_prediction intent -> pre-fill Prediction View and switch!
        if intent_res.intent == "podium_prediction":
            _prefill_prediction_view(active_entities, extraction.pre_race_overrides)
            st.rerun()

        # Step I: Execute parameterised Cypher + generate side-by-side LLM answers
        turn_record = run_kg_turn(user_input, intent_res.intent, active_entities)
        st.session_state.chat_history.append(turn_record)
        st.rerun()


# ===========================================================================
# VIEW 2: PODIUM PREDICTION & EXPLAINER VIEW
# ===========================================================================
else:
    st.markdown("<div class='retro-section-bar'>VIEW 02 // MILESTONE 1 PODIUM PREDICTOR & LIVE XAI EXPLAINER</div>", unsafe_allow_html=True)

    # Quick Test Preset Selector
    pcol1, pcol2 = st.columns([3, 1])
    with pcol1:
        preset_choice = st.selectbox("Quick Test Presets", list(PREDICTION_PRESETS.keys()), index=0)
    with pcol2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Load Preset", use_container_width=True):
            preset_spec = PREDICTION_PRESETS[preset_choice]
            if preset_spec is None:
                vals, defaulted, meta = predictor.lookup_driver_race(driver_id=None)
            else:
                drv_name, gp_name, yr = preset_spec
                ext_p = extractor.extract(f"{drv_name} {gp_name} {yr}")
                drv_p = ext_p.entities.get("driver", {})
                vals, defaulted, meta = predictor.lookup_driver_race(
                    driver_id=drv_p.get("driverId"),
                    race_name=gp_name,
                    season=yr,
                )
            st.session_state.pred_form_values = vals
            st.session_state.pred_defaulted = defaulted
            st.session_state.pred_meta = meta
            st.session_state.pred_form_version += 1
            st.session_state.pred_output = None
            st.session_state.pred_prev_prob = None
            st.session_state.pred_prerace_facts = {}
            st.session_state.pred_llm_text = None
            st.session_state.pred_llm_error = None
            st.rerun()

    meta = st.session_state.pred_meta
    defaulted_fields: set[str] = st.session_state.pred_defaulted
    current_vals: dict = st.session_state.pred_form_values

    st.info(
        f"**Target Entry:** {meta.get('driver_name', 'Driver')} — **{meta.get('race_label', 'Custom Pre-Race Input')}**. "
        "Fields styled in **dashed gray (#E6E6E2)** were not supplied in chat and hold default values; edit any field and press **Predict**."
    )

    # True retro dashed-gray styling for defaulted inputs (by aria-label + container)
    aria_css_rules = []
    for fname in defaulted_fields:
        if fname in FEATURE_SPECS:
            sp = FEATURE_SPECS[fname]
            lbl_str = f"{sp.label} [{sp.min_val:g}..{sp.max_val:g}]".replace('"', '\\"')
            aria_css_rules.append(
                f'.stTextInput input[aria-label="{lbl_str}"] '
                f'{{ background-color: #E6E6E2 !important; color: #5C5C5C !important; border: 1.5px dashed #5C5C5C !important; }}'
            )
    aria_css_block = "\n        ".join(aria_css_rules)

    st.markdown(
        f"""
        <style>
        .defaulted-badge {{
            display: inline-block;
            background-color: #E6E6E2;
            color: #5C5C5C;
            border: 1px dashed #5C5C5C;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            padding: 1px 6px;
            margin-bottom: 2px;
        }}
        div[data-testid="stElementContainer"]:has(.defaulted-badge) + div[data-testid="stElementContainer"] input,
        div[data-testid="stElementContainer"]:has(.defaulted-badge) + div[data-testid="stElementContainer"] div[data-baseweb="select"] > div,
        div.element-container:has(.defaulted-badge) + div.element-container input,
        div.element-container:has(.defaulted-badge) + div.element-container div[data-baseweb="select"] > div {{
            background-color: #E6E6E2 !important;
            color: #5C5C5C !important;
            border: 1.5px dashed #5C5C5C !important;
        }}
        {aria_css_block}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.form("podium_prediction_form"):
        raw_form_inputs: dict[str, str] = {}
        supplied_map = meta.get("supplied_source", {})
        for group_name, group_cols in FEATURE_GROUPS.items():
            st.markdown(f"<div class='retro-section-bar'>{group_name.upper()} FEATURES</div>", unsafe_allow_html=True)
            cols = st.columns(3)
            for idx, fname in enumerate(group_cols):
                spec = FEATURE_SPECS[fname]
                with cols[idx % 3]:
                    is_def = fname in defaulted_fields
                    if is_def:
                        st.markdown(
                            f"<span class='defaulted-badge'>DEFAULTED // {html.escape(spec.unit)}</span>",
                            unsafe_allow_html=True,
                        )
                    else:
                        src_tag = "FROM CHAT" if supplied_map.get(fname) == "from_chat" else "RESOLVED"
                        st.caption(f"{src_tag} · {spec.unit}")

                    init_val = current_vals.get(fname, "")
                    widget_label = f"{spec.label} [{spec.min_val:g}..{spec.max_val:g}]"
                    widget_key = f"inp_{st.session_state.pred_form_version}_{fname}"

                    if spec.dtype == "bool":
                        bool_options = ["0 (No)", "1 (Yes)"]
                        try:
                            bool_idx = 1 if init_val not in ("", None) and float(init_val) == 1.0 else 0
                        except (TypeError, ValueError):
                            bool_idx = 0
                        sel = st.selectbox(
                            label=widget_label,
                            options=bool_options,
                            index=bool_idx,
                            help=spec.help_text,
                            key=widget_key,
                        )
                        raw_form_inputs[fname] = "1" if sel.startswith("1") else "0"
                    else:
                        # Unclamped text_input so TAs can test missing / out-of-range refusals
                        raw_form_inputs[fname] = st.text_input(
                            label=widget_label,
                            value="" if init_val is None else str(init_val),
                            help=spec.help_text,
                            key=widget_key,
                        )

        submitted = st.form_submit_button("Predict Podium & Explain", type="primary", use_container_width=True)

    if submitted:
        cleaned_features, validation_errors = validate_manual_features(raw_form_inputs)
        if validation_errors:
            # Section 4.a.2: Refuse missing/out-of-range inputs clearly and return NO probability
            st.session_state.pred_output = None
            st.session_state.pred_llm_text = None
            st.session_state.pred_llm_error = None
            st.error("**Input Validation Failed — No probability returned:**\n\n" + "\n".join(f"- {e}" for e in validation_errors))
        else:
            assert cleaned_features is not None
            prior_out = st.session_state.pred_output
            st.session_state.pred_prev_prob = prior_out.probability if prior_out is not None else None

            st.session_state.pred_form_values = cleaned_features
            st.session_state.pred_defaulted = set()

            pred_out = predictor.predict_and_explain(cleaned_features)
            st.session_state.pred_output = pred_out

            # Retrieve strictly pre-race KG facts (r.date < race_date_iso) using pred_meta["driverId"]
            prerace_facts: Dict[str, Any] = {}
            pred_driver_id = meta.get("driverId")
            if pred_driver_id is not None and meta.get("race_date_iso"):
                try:
                    prerace_facts = fetch_strictly_prerace_context(
                        neo,
                        driver_id=int(pred_driver_id),
                        constructor_id=meta.get("constructorId"),
                        circuit_id=meta.get("circuitId"),
                        race_date_iso=meta["race_date_iso"],
                    )
                except Exception:
                    prerace_facts = {}
            st.session_state.pred_prerace_facts = prerace_facts

            exp_messages = build_prediction_explainer_prompt(
                driver_name=meta.get("driver_name", "Driver"),
                race_label=meta.get("race_label", "Race"),
                probability=pred_out.probability,
                threshold=pred_out.threshold,
                predicted_podium=pred_out.predicted_podium,
                feature_values=pred_out.feature_values,
                top_positive_shap=pred_out.top_positive_shap,
                top_negative_shap=pred_out.top_negative_shap,
                global_shap_summary=pred_out.global_shap_summary,
                prerace_kg_facts=prerace_facts,
            )
            pred_fallback_rows = build_prediction_fallback_rows(
                driver_name=meta.get("driver_name", "Driver"),
                race_label=meta.get("race_label", "Race"),
                probability=pred_out.probability,
                threshold=pred_out.threshold,
                predicted_podium=pred_out.predicted_podium,
                top_positive_shap=pred_out.top_positive_shap,
                top_negative_shap=pred_out.top_negative_shap,
                prerace_kg_facts=prerace_facts,
            )
            llm_exp = llm.generate(
                settings.models[model_a_id],
                exp_messages,
                fallback_rows=pred_fallback_rows,
                scope_note=PREDICTION_FALLBACK_SCOPE_NOTE,
                max_tokens=420,
            )
            st.session_state.pred_llm_text = llm_exp.answer
            st.session_state.pred_llm_error = llm_exp.error_banner

            log_turn(
                settings.log_path,
                {
                    "view": "prediction",
                    "driver": meta.get("driver_name"),
                    "race": meta.get("race_label"),
                    "features": pred_out.feature_values,
                    "probability": pred_out.probability,
                    "threshold": pred_out.threshold,
                    "predicted_podium": pred_out.predicted_podium,
                    "top_positive_shap": pred_out.top_positive_shap,
                    "top_negative_shap": pred_out.top_negative_shap,
                    "prompt": exp_messages,
                    "answer": llm_exp.answer,
                    "model": llm_exp.model_id,
                    "latency_ms": llm_exp.latency_ms,
                    "input_tokens": llm_exp.input_tokens,
                    "output_tokens": llm_exp.output_tokens,
                },
            )

    # Display Prediction Metrics + Dual XAI Tabs + Consensus Badge + Pre-Race Leakage Audit
    if st.session_state.pred_output is not None:
        out = st.session_state.pred_output
        prev_prob = st.session_state.pred_prev_prob
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        if prev_prob is not None:
            delta_pp = (out.probability - prev_prob) * 100.0
            delta_str = f"Δ {delta_pp:+.1f} pp vs prior (τ = {out.threshold:.1%})"
        else:
            delta_str = f"Milestone 1 τ = {out.threshold:.1%}"
        m1.metric("Podium Probability Score", f"{out.probability:.1%}", delta_str)
        m2.metric("Predicted Class", "PODIUM (TOP 3)" if out.predicted_podium else "OUTSIDE TOP 3")
        actual_pos = meta.get("actual_finish")
        m3.metric(
            "Actual Finish (Historical)",
            f"P{actual_pos} ({meta.get('actual_status')})" if actual_pos is not None else "Unknown / Future",
        )

        # Cross-Method XAI Consensus Badge (SHAP ∩ LIME)
        consensus = out.xai_consensus or compute_xai_consensus(
            out.top_positive_shap, out.top_negative_shap, out.lime_contributions, k=3
        )
        shared_str = ", ".join(consensus.get("shared_features", [])) or "none"
        st.markdown(
            f"<div class='retro-consensus-badge'>"
            f"<strong>XAI CONSENSUS: {consensus.get('agree_count', 0)}/{consensus.get('k', 3)} "
            f"TOP FEATURES AGREE (SHAP ∩ LIME)</strong>"
            f" &nbsp;|&nbsp; Overlap: <code>{html.escape(shared_str)}</code>"
            f" &nbsp;|&nbsp; SHAP top-3: <code>{html.escape(', '.join(consensus.get('shap_top', [])))}</code>"
            f" &nbsp;|&nbsp; LIME top-3: <code>{html.escape(', '.join(consensus.get('lime_top', [])))}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )

        left_plot, right_text = st.columns([1.15, 1])
        with left_plot:
            st.markdown("<div class='retro-section-bar'>LIVE LOCAL EXPLANATION // SHAP & LIME</div>", unsafe_allow_html=True)
            tab_shap, tab_lime = st.tabs(["SHAP Plot", "LIME Plot"])
            with tab_shap:
                st.pyplot(out.shap_figure)
            with tab_lime:
                if out.lime_figure is not None:
                    st.pyplot(out.lime_figure)
                with st.expander("VIEW LIVE LIME WEIGHTS TABLE"):
                    st.dataframe(pd.DataFrame(out.lime_contributions), use_container_width=True, hide_index=True)

        with right_text:
            st.markdown("<div class='retro-section-bar'>PLAIN-LANGUAGE F1 FAN EXPLANATION</div>", unsafe_allow_html=True)
            if st.session_state.pred_llm_error:
                st.error(st.session_state.pred_llm_error)
            st.write(st.session_state.pred_llm_text)

            # Strictly Pre-Race KG Context Card + Leakage-Audit Stamp
            race_date_iso = meta.get("race_date_iso")
            prerace_ctx = st.session_state.pred_prerace_facts or {}
            if race_date_iso:
                audit_clause = f"WHERE r.date < date('{race_date_iso}')"
                audit_status = "ZERO POST-RACE ROWS PERMITTED"
            else:
                audit_clause = "NO HISTORICAL RACE DATE BOUND (CUSTOM/HYPOTHETICAL)"
                audit_status = "ZERO POST-RACE ROWS QUERIED"

            st.markdown(
                f"<div class='retro-audit-card'>"
                f"<div class='retro-audit-stamp'>PRE-RACE LEAKAGE AUDIT // {html.escape(audit_clause)} · {audit_status}</div>"
                f"<div style='font-family:\"IBM Plex Mono\",monospace; font-size:0.75rem; color:#5C5C5C;'>"
                f"Strictly pre-race KG evidence passed to the explanation prompt:"
                f"</div></div>",
                unsafe_allow_html=True,
            )
            if any(prerace_ctx.values()):
                if prerace_ctx.get("driver_circuit_history"):
                    st.markdown("**Driver Prior History at Circuit**")
                    st.json(prerace_ctx["driver_circuit_history"])
                if prerace_ctx.get("constructor_recent_reliability"):
                    st.markdown("**Constructor Recent Reliability (Last 20 Entries)**")
                    st.json(prerace_ctx["constructor_recent_reliability"])
            else:
                st.caption(
                    "No prior circuit/constructor KG facts retrieved for this entry (custom scenario or Neo4j offline); "
                    "zero post-race data ever enters the explanation prompt."
                )

# app.py
from __future__ import annotations

import base64
import html
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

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
from src.nlu.intent_classifiers import (
    EmbeddingIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from src.pipeline.logger import log_turn
from src.pipeline.mascot import (
    TRIO_CSS,
    clean_html,
    ensure_trio_assets,
    render_mistral_slider_hero_html,
    trio_html_widget,
)
from src.pipeline.session_manager import SessionCache
from src.pipeline.subgraph_view import render_mpl_figure, render_retrieval_trace
from src.prediction.feature_builder import (
    FEATURE_GROUPS,
    FEATURE_SPECS,
    FEATURES,
    TRAIN_END,
    VALIDATION_END,
    validate_manual_features,
)
from src.prediction.podium_model import SavedPodiumPredictor, compute_xai_consensus

st.set_page_config(page_title="Aperture F1 Telemetry.", page_icon="◎", layout="wide")

APP_DIR = Path(__file__).resolve().parent
MILESTONE2_EXPECTED_NODES = 51113
MILESTONE2_EXPECTED_RELS = 163510
MILESTONE2_EXPECTED_LABELS = {
    "Circuit", "Constructor", "Driver", "PitStop", "Qualifying", "Race", "Result", "Season", "Status"
}

DEMO_SCENARIOS: List[Tuple[str, str]] = [
    ("01 · Multi-hop circuit", "How many wins did Lewis Hamilton have at Silverstone before 2020?"),
    ("02 · Follow-up turn", "And in 2020?"),
    ("03 · Ambiguous surname", "How many wins did Schumacher have in 2004?"),
    ("04 · Out-of-scope refusal", "What is Max Verstappen's annual salary?"),
    ("05 · Chat to prediction", "Predict Lando Norris at the 2024 Miami Grand Prix"),
]

HERO_STARTER_PROMPTS: List[Tuple[str, str]] = [
    ("Hamilton at Silverstone pre-2020", "How many wins did Lewis Hamilton have at Silverstone before 2020?"),
    ("Norris vs Ricciardo at McLaren", "Who finished ahead more often, Norris or Ricciardo at McLaren?"),
    ("2020–2021 driver team changes", "Which drivers changed teams between 2020 and 2021?"),
    ("Predict Norris · 2024 Miami GP", "Predict Lando Norris at the 2024 Miami Grand Prix"),
]

PREDICTION_PRESETS: Dict[str, Tuple[str, str, int] | None] = {
    "Blank Manual Form": None,
    "Verstappen — 2023 Bahrain GP": ("Max Verstappen", "Bahrain Grand Prix", 2023),
    "Norris — 2024 Miami GP": ("Lando Norris", "Miami Grand Prix", 2024),
    "Leclerc — 2022 Monaco GP": ("Charles Leclerc", "Monaco Grand Prix", 2022),
    "Sargeant — 2023 Bahrain GP": ("Logan Sargeant", "Bahrain Grand Prix", 2023),
}

# ---------------------------------------------------------------------------
# Editorial Hairline-Grid + Aperture Iris + Pixel Telemetry Sprite CSS
# ---------------------------------------------------------------------------
EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;1,400&family=Space+Grotesk:wght@400;500;600&display=swap');

:root {
    --paper: #F7F7F5;
    --sidebar: #EFEFED;
    --ink: #181818;
    --rule: #D6D6D0;
    --graphite: #5C5C5C;
    --muted: #E6E6E2;
    --steel: #5E7291;
    --rust: #B04A3A;
}

html, body, [class*="css"], .stApp {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
    font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-weight: 400;
}

code, pre, .stCode, .stCodeBlock {
    font-family: 'IBM Plex Mono', Consolas, monospace !important;
}

/* Strip generic box shadows & heavy card chrome globally */
* {
    box-shadow: none !important;
}

/* Editorial typography */
.ed-h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    font-size: 1.65rem;
    letter-spacing: -0.02em;
    line-height: 1.15;
    color: var(--ink);
    margin: 0;
}
.ed-h2 {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    font-size: 1.35rem;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: var(--ink);
    margin: 6px 0 4px 0;
}
.ed-label {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--graphite);
    margin-bottom: 4px;
}
.ed-subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.04em;
    color: var(--graphite);
    margin-top: 4px;
}
.ed-hairline {
    border-top: 1px solid var(--rule);
    margin: 14px 0;
}
.ed-section-head {
    border-top: 1px solid var(--rule);
    padding-top: 10px;
    margin: 18px 0 10px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--graphite);
}

/* Top header bar + 4px monochrome pixel checkered hairline */
.ed-masthead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 4px 0 14px 0;
    border-bottom: 1px solid var(--ink);
}
.ed-masthead-left {
    display: flex;
    align-items: center;
    gap: 14px;
}
.ed-checkered-rule {
    height: 4px;
    width: 100%;
    margin-bottom: 22px;
    background-image: repeating-conic-gradient(#181818 0% 25%, #E6E6E2 0% 50%);
    background-size: 4px 4px;
}

/* Aperture 8-blade stepped mechanical rotation */
@keyframes aperture-tick {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}
.aperture-iris-rot {
    transform-origin: 18px 18px;
    animation: aperture-tick 24s steps(8, end) infinite;
}

/* Stepped pixel-art telemetry signal animation */
@keyframes px-pulse-1 { 0%, 100% { opacity: 1; } 50% { opacity: 0.25; } }
@keyframes px-pulse-2 { 0%, 25% { opacity: 0.25; } 50%, 100% { opacity: 1; } }
@keyframes px-pulse-3 { 0%, 50% { opacity: 0.25; } 75%, 100% { opacity: 1; } }
.px-sig-1 { animation: px-pulse-1 1.6s steps(4, end) infinite; }
.px-sig-2 { animation: px-pulse-2 1.6s steps(4, end) infinite; }
.px-sig-3 { animation: px-pulse-3 1.6s steps(4, end) infinite; }

/* Sidebar: clean #EFEFED band separated by 1px hairline */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar) !important;
    border-right: 1px solid var(--rule) !important;
}
.ed-sidebar-group {
    border-top: 1px solid var(--rule);
    padding-top: 10px;
    margin-top: 12px;
    margin-bottom: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--graphite);
}

/* Metrics: flat transparent canvas with ONLY 1px solid #181818 top rule */
div[data-testid="stMetric"] {
    background-color: transparent !important;
    border: none !important;
    border-top: 1px solid var(--ink) !important;
    border-radius: 0px !important;
    padding: 10px 4px 4px 0 !important;
}
div[data-testid="stMetricLabel"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: var(--graphite) !important;
}
div[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
}

/* Chat messages: flat editorial log rows separated by 1px bottom hairline */
div[data-testid="stChatMessage"] {
    background-color: transparent !important;
    border: none !important;
    border-bottom: 1px solid var(--rule) !important;
    border-radius: 0px !important;
    padding: 14px 0 18px 0 !important;
    margin-bottom: 0px !important;
}

/* Side-by-side Model A vs Model B hairline divider & minimalist header */
.ed-model-col-a {
    border-right: 1px solid var(--rule);
    padding-right: 16px;
}
.ed-model-head {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    padding-bottom: 6px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--ink);
}

/* Inline monospace ledger rows & 6x6 flat pixel status squares */
.ed-ledger {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    border-top: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    padding: 7px 0;
    margin: 10px 0 12px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: var(--graphite);
}
.ed-ledger strong {
    color: var(--ink);
    font-weight: 500;
}
.ed-telemetry-line {
    border-top: 1px solid var(--rule);
    padding-top: 6px;
    margin-top: 10px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: var(--graphite);
}
.px-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    vertical-align: middle;
    margin-right: 5px;
    margin-top: -1px;
}
.px-dot-steel { background-color: var(--steel); }
.px-dot-rust  { background-color: var(--rust); }
.px-dot-gray  { background-color: var(--graphite); }
.px-dot-ink   { background-color: var(--ink); }

/* Buttons: flat square 2px radius, 1px #181818 border, instant invert on hover */
.stButton > button, .stDownloadButton > button {
    border-radius: 2px !important;
    border: 1px solid var(--ink) !important;
    background-color: transparent !important;
    color: var(--ink) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0.42rem 0.75rem !important;
    transition: none !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: var(--ink) !important;
    color: var(--paper) !important;
}
.stFormSubmitButton > button, .stButton > button[kind="primary"] {
    border-radius: 2px !important;
    border: 1px solid var(--ink) !important;
    background-color: var(--ink) !important;
    color: var(--paper) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    transition: none !important;
}
.stFormSubmitButton > button:hover, .stButton > button[kind="primary"]:hover {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
}

/* Expanders: flat hairline dividers (no box) */
details, div[data-testid="stExpander"] {
    border: none !important;
    border-top: 1px solid var(--rule) !important;
    border-bottom: 1px solid var(--rule) !important;
    border-radius: 0px !important;
    background-color: transparent !important;
}

/* Inputs & selectboxes: crisp 1px borders, 2px radius */
.stTextInput input, div[data-baseweb="select"] > div {
    border-radius: 2px !important;
    border: 1px solid var(--ink) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
}

/* Alerts: clean 1px hairline border on paper */
div[data-testid="stAlert"] {
    border-radius: 0px !important;
    border: 1px solid var(--rule) !important;
    background-color: var(--sidebar) !important;
}

/* Generous bottom space so content never hides behind chat input */
.block-container {
    padding-bottom: 5.5rem !important;
}

/* Conversational left-user / right-response layout with sticky animated Trio */
.ed-user-row {
    display: flex;
    justify-content: flex-start;
    margin: 18px 0 12px 0;
}
.ed-user-bubble {
    max-width: 68%;
    min-width: 240px;
    background-color: #FFFFFF;
    border: 1px solid var(--ink);
    padding: 12px 16px;
}
.ed-user-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--graphite);
    margin-bottom: 5px;
}
.ed-user-text {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.98rem;
    line-height: 1.45;
    color: var(--ink);
}
.ed-turn-sep {
    border-top: 1px solid var(--rule);
    margin: 18px 0 14px 0;
}
div[data-testid="stLayoutWrapper"]:has(.trio-sticky-anchor),
div[data-testid="stHorizontalBlock"]:has(.trio-sticky-anchor),
div[data-testid="stVerticalBlock"]:has(.trio-sticky-anchor) {
    overflow: visible !important;
}
div[data-testid="stHorizontalBlock"]:has(.trio-sticky-anchor) {
    align-items: stretch !important;
}
div[data-testid="stColumn"]:has(.trio-sticky-anchor) {
    position: sticky !important;
    top: 80px !important;
    align-self: flex-start !important;
    z-index: 4 !important;
}
.trio-sticky-anchor {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 4px 4px 10px 4px;
}
.trio-sticky-perch {
    width: 100%;
    max-width: 210px;
    display: flex;
    justify-content: center;
    padding-bottom: 0px;
}
.trio-sprite-wrap img {
    image-rendering: pixelated !important;
    image-rendering: crisp-edges !important;
}
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .trio-sticky-anchor) > div[data-testid="stColumn"]:nth-child(1) {
    border-right: 1px solid var(--rule);
    padding-right: 22px !important;
}

/* Mistral-style landing page hero styles */
.ed-hero-wrap {
    max-width: 780px;
    margin: 26px auto 18px auto;
    text-align: center;
}
.ed-hero-perch {
    border-bottom: 1px solid var(--ink);
    display: flex;
    justify-content: center;
    padding: 12px 0 0 0;
    margin: 0 auto 18px auto;
    max-width: 340px;
}
.ed-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    font-size: 1.75rem;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 6px 0 6px 0;
}
.ed-hero-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: var(--graphite);
    letter-spacing: 0.04em;
    margin-bottom: 18px;
}
.ed-trio-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--graphite);
    margin-bottom: 6px;
}

/* Defaulted field inline 10px monospace tag (no bulky pill) */
.defaulted-tag {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.08em;
    color: var(--graphite);
    text-transform: uppercase;
    margin-bottom: 2px;
}
.supplied-tag {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.08em;
    color: var(--ink);
    text-transform: uppercase;
    margin-bottom: 2px;
}
</style>
"""

st.markdown(clean_html(EDITORIAL_CSS), unsafe_allow_html=True)
st.markdown(TRIO_CSS, unsafe_allow_html=True)


def _aperture_logo_markup() -> str:
    """Return custom assets/logo.png if present, else inline 8-blade Aperture optical-iris SVG."""
    custom_logo = APP_DIR / "assets" / "logo.png"
    if custom_logo.exists():
        b64 = base64.b64encode(custom_logo.read_bytes()).decode("ascii")
        return f"<img src='data:image/png;base64,{b64}' width='40' height='40' alt='Logo' style='display:block;' />"

    # Mathematically exact 8-blade tangential optical shutter iris (Aperture Science 1970s style)
    return clean_html("""
<svg width="40" height="40" viewBox="0 0 36 36" xmlns="http://www.w3.org/2000/svg" aria-label="Aperture 8-blade iris">
<defs>
<clipPath id="iris-clip"><circle cx="18" cy="18" r="16.2"/></clipPath>
</defs>
<g class="aperture-iris-rot" clip-path="url(#iris-clip)">
<circle cx="18" cy="18" r="16.2" fill="#181818"/>
<polygon points="23.8,15.6 20.4,12.2 15.6,12.2 12.2,15.6 12.2,20.4 15.6,23.8 20.4,23.8 23.8,20.4" fill="#F7F7F5"/>
<line x1="23.8" y1="15.6" x2="23.8" y2="35.0" stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="20.4" y1="12.2" x2="34.1" y2="25.9" stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="15.6" y1="12.2" x2="35.0" y2="12.2" stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="12.2" y1="15.6" x2="25.9" y2="1.9"  stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="12.2" y1="20.4" x2="12.2" y2="1.0"  stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="15.6" y1="23.8" x2="1.9"  y2="10.1" stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="20.4" y1="23.8" x2="1.0"  y2="23.8" stroke="#F7F7F5" stroke-width="1.65"/>
<line x1="23.8" y1="20.4" x2="10.1" y2="34.1" stroke="#F7F7F5" stroke-width="1.65"/>
</g>
<circle cx="18" cy="18" r="16.2" fill="none" stroke="#181818" stroke-width="1.0"/>
</svg>
""")


PIXEL_F1_SPRITE_SVG = clean_html("""
<svg width="96" height="26" viewBox="0 0 44 12" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-label="Red F1 pixel telemetry sprite">
<rect x="2"  y="2" width="2" height="3" fill="#B04A3A"/>
<rect x="4"  y="4" width="6" height="2" fill="#C43C2E"/>
<rect x="10" y="3" width="6" height="3" fill="#C43C2E"/>
<rect x="14" y="2" width="3" height="2" fill="#5E7291"/>
<rect x="16" y="4" width="11" height="2" fill="#C43C2E"/>
<rect x="27" y="5" width="4" height="1" fill="#C43C2E"/>
<rect x="29" y="6" width="3" height="2" fill="#B04A3A"/>
<rect x="10" y="4" width="4" height="1" fill="#F7F7F5"/>
<rect x="5"  y="6" width="4" height="4" fill="#181818"/>
<rect x="6"  y="7" width="2" height="2" fill="#F7F7F5"/>
<rect x="23" y="6" width="4" height="4" fill="#181818"/>
<rect x="24" y="7" width="2" height="2" fill="#F7F7F5"/>
<rect class="px-sig-1" x="35" y="7" width="2" height="3" fill="#C43C2E"/>
<rect class="px-sig-2" x="38" y="5" width="2" height="5" fill="#5E7291"/>
<rect class="px-sig-3" x="41" y="3" width="2" height="7" fill="#181818"/>
</svg>
""")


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
        return "FALLBACK", "px-dot-gray"
    ok, _ = _grounded_numbers_status(resp.answer, rows, question)
    return ("GROUNDED", "px-dot-steel") if ok else ("CHECK NUMBERS", "px-dot-rust")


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

    tok_str = f"{resp_a.output_tokens} vs {resp_b.output_tokens} out"

    if not rows:
        agree_dot, agree_lbl = "px-dot-steel", "AGREE (0 ROWS)"
    else:
        nums_a = _extract_core_numbers(resp_a.answer, rows, question)
        nums_b = _extract_core_numbers(resp_b.answer, rows, question)
        if nums_a == nums_b and (nums_a or not any(re.search(r"\d", str(v)) for r in rows for v in r.values() if v is not None)):
            agree_dot, agree_lbl = "px-dot-steel", "NUMERIC MATCH"
        elif nums_a & nums_b:
            agree_dot, agree_lbl = "px-dot-gray", "PARTIAL MATCH"
        else:
            agree_dot, agree_lbl = "px-dot-rust", "NUMERIC DIFF"

    lbl_a, dot_a = _grounding_label(resp_a, rows, question)
    lbl_b, dot_b = _grounding_label(resp_b, rows, question)

    st.markdown(
        f"<div class='ed-ledger'>"
        f"<span>FASTER <strong>{html.escape(faster_str)}</strong></span>"
        f"<span>TOKENS <strong>{html.escape(tok_str)}</strong></span>"
        f"<span><span class='px-dot {agree_dot}'></span><strong>{agree_lbl}</strong></span>"
        f"<span>A ({html.escape(short_a)}) <span class='px-dot {dot_a}'></span><strong>{lbl_a}</strong></span>"
        f"<span>B ({html.escape(short_b)}) <span class='px-dot {dot_b}'></span><strong>{lbl_b}</strong></span>"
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
    llm_clf = LLMIntentClassifier(
        llm_client=llm,
        model_cfg=settings.models.get("qwen/qwen3.8-27b"),
        model_id="qwen/qwen3.8-27b",
    )
    predictor = SavedPodiumPredictor(Path("artifacts/m1_podium_bundle.joblib"), settings.data_dir)
    schema_status = neo.get_schema_counts()
    return settings, neo, extractor, neural_clf, rule_clf, llm_clf, llm, predictor, schema_status


settings, neo, extractor, neural_clf, rule_clf, llm_clf, llm, predictor, schema_status = init_services()
# Checked per rerun (mtime-guarded, <1 ms) so Krita edits to assets/trio_*.png hot-reload on refresh
trio_assets = ensure_trio_assets(APP_DIR / "assets")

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
if "trio_just_replied" not in st.session_state:
    st.session_state.trio_just_replied = False

cache: SessionCache = st.session_state.session_cache


def _render_trio_rail(
    slot: Any,
    *,
    generating: bool = False,
    talk_briefly: bool = False,
    blush_question: bool = False,
    pip: str | None = None,
    height_px: int = 176,
) -> None:
    """Render the single sticky Trio companion on the right side (idle + random hello, brief talk, blush '?', or RPG '...')."""
    idle_path = trio_assets.get("idle") or trio_assets.get("clean")
    talk_path = trio_assets.get("talk") or idle_path
    blush_path = trio_assets.get("blush") or idle_path
    if idle_path is None:
        return
    if generating and talk_path is not None:
        markup = trio_html_widget(
            talk_path,
            height_px=height_px,
            pip=pip,
            night_auto=True,
            show_tooltip=False,
            rpg_thinking=True,
        )
    elif blush_question and blush_path is not None:
        markup = trio_html_widget(
            blush_path,
            height_px=height_px,
            pip=pip,
            night_auto=True,
            show_tooltip=False,
            rpg_question=True,
        )
    else:
        markup = trio_html_widget(
            idle_path,
            height_px=height_px,
            pip=pip,
            night_auto=True,
            show_tooltip=False,
            talk_briefly_path=talk_path if talk_briefly else None,
            rpg_thinking=False,
            idle_checkin=True,
        )
    slot.markdown(
        clean_html(f"""
<div class="trio-sticky-anchor">
<div class="trio-sticky-perch">{markup}</div>
</div>
"""),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Clean Editorial Top Header Bar + Pixel F1 Sprite + 4px Pixel Checkered Rule
# (No Trio here so there is ALWAYS only one Trio on screen at a time)
# ---------------------------------------------------------------------------
st.markdown(
    clean_html(f"""
<div class="ed-masthead" style="padding-bottom: 12px;">
<div class="ed-masthead-left">
{_aperture_logo_markup()}
<div>
<div class="ed-h1">Aperture F1 Telemetry.</div>
<div class="ed-subtitle">Neo4j KG 1950–2024 · Saved M1 Classifier τ=0.809 · Grounded LLM</div>
</div>
</div>
<div style="display:flex; align-items:center; padding-right:6px;">{PIXEL_F1_SPRITE_SVG}</div>
</div>
<div class="ed-checkered-rule"></div>
"""),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar: Navigation, Model Settings, Demo Buttons, Cache, Schema & Logs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<span class='ed-label'>SYSTEM CONSOLE</span>", unsafe_allow_html=True)
    view_choice = st.radio(
        "Active View",
        ["Chat Assistant", "Podium Prediction"],
        index=0 if st.session_state.active_view == "Chat Assistant" else 1,
    )
    st.session_state.active_view = view_choice

    st.markdown("<div class='ed-sidebar-group'>LLM COMPARISON</div>", unsafe_allow_html=True)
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
    classifier_options = ["Rule-Based", "LLM Classifier", "Neural Embeddings"]
    default_clf_label = "LLM Classifier" if os.getenv("GROQ_API_KEY", "").strip() else "Rule-Based"
    classifier_choice = st.radio(
        "Intent Classifier",
        classifier_options,
        index=classifier_options.index(default_clf_label),
    )

    st.markdown("<div class='ed-sidebar-group'>DEMO SCENARIOS</div>", unsafe_allow_html=True)
    for btn_label, demo_prompt in DEMO_SCENARIOS:
        if st.button(btn_label, width="stretch", key=f"demo_{btn_label}"):
            st.session_state.active_view = "Chat Assistant"
            st.session_state.queued_chat_input = demo_prompt
            st.rerun()

    st.markdown("<div class='ed-sidebar-group'>SESSION ENTITY CACHE</div>", unsafe_allow_html=True)
    st.caption("Persists across follow-ups; out-of-scope turns preserve cache.")
    cache_view = cache.display_dict()
    st.table(pd.DataFrame(list(cache_view.items()), columns=["Slot", "Cached Value"]))
    if st.button("Reset session & chat", width="stretch"):
        st.session_state.chat_history = []
        st.session_state.session_cache = SessionCache()
        st.rerun()

    st.markdown("<div class='ed-sidebar-group'>SCHEMA & TURN LOGS</div>", unsafe_allow_html=True)
    if schema_status.get("online"):
        n_cnt = schema_status["nodes"]
        r_cnt = schema_status["relationships"]
        labels_set = set(schema_status.get("labels", []))
        intact = (
            n_cnt == MILESTONE2_EXPECTED_NODES
            and r_cnt == MILESTONE2_EXPECTED_RELS
            and MILESTONE2_EXPECTED_LABELS.issubset(labels_set)
        )
        status_lbl = "M2 SCHEMA INTACT" if intact else f"{len(labels_set)} LABELS LOADED"
        st.markdown(
            f"<div class='ed-ledger' style='margin:4px 0 8px 0;'>"
            f"<span><span class='px-dot px-dot-steel'></span><strong>NEO4J ONLINE</strong></span>"
            f"<span>{n_cnt:,} nodes · {r_cnt:,} rels · {status_lbl}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='ed-ledger' style='margin:4px 0 8px 0;'>"
            "<span><span class='px-dot px-dot-gray'></span><strong>NEO4J OFFLINE</strong></span>"
            "<span>schema check unavailable</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    recent_logs, raw_log_text = _read_recent_logs(settings.log_path, limit=5)
    with st.expander(f"Recent turn logs ({len(recent_logs)} shown)", expanded=False):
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
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
            st.download_button(
                "Download chat_turns.jsonl",
                data=raw_log_text,
                file_name="chat_turns.jsonl",
                mime="application/json",
                width="stretch",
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
    dot = "px-dot-steel" if is_grounded else "px-dot-rust"
    ground_str = "grounded digits" if is_grounded else f"unmatched: {', '.join(extra[:4])}"
    st.markdown(
        f"<div class='ed-telemetry-line'>"
        f"{resp.latency_ms:.0f} ms · {resp.input_tokens}/{resp.output_tokens} tok · "
        f"{html.escape(mode.lower())} · <span class='px-dot {dot}'></span>{html.escape(ground_str)}"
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
        resp_a = llm.generate(settings.models[model_a_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note, max_tokens=900)
        resp_b = llm.generate(settings.models[model_b_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note, max_tokens=900)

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
    just_replied = bool(st.session_state.trio_just_replied)
    st.session_state.trio_just_replied = False

    hero_slot = None
    live_first_turn_slot = None
    live_user_slot = None
    trio_rail_slot = None

    if not st.session_state.chat_history:
        # Landing state: Mistral-style interactive Morning City <-> Night City wipe slider with ONE big Trio
        hero_slot = st.empty()
        with hero_slot.container():
            if trio_assets.get("idle"):
                components.html(
                    render_mistral_slider_hero_html(
                        APP_DIR / "assets",
                        kicker="MEET TRIO · APERTURE F1 NEO4J GRAPH-RAG CO-PILOT",
                        headline_line1="Built for Grounded F1.",
                        headline_line2="Ask Trio anything.",
                    ),
                    height=402,
                    scrolling=False,
                )
            st.markdown(
                clean_html("""
<div class="ed-hero-sub" style="text-align:center; margin: 8px auto 16px auto; max-width: 720px;">
Every fact comes from the unchanged Milestone 2 Neo4j Knowledge Graph (1950–2024) or the saved Milestone 1 podium model (τ = 0.809).
</div>
"""),
                unsafe_allow_html=True,
            )
            hcols = st.columns(len(HERO_STARTER_PROMPTS))
            for col, (short_lbl, full_q) in zip(hcols, HERO_STARTER_PROMPTS):
                with col:
                    if st.button(short_lbl, width="stretch", key=f"hero_{short_lbl}"):
                        st.session_state.queued_chat_input = full_q
                        st.rerun()
            st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)
        live_first_turn_slot = st.empty()
    else:
        st.markdown("<span class='ed-label'>VIEW 01 · SYMBOLIC GRAPH-RAG</span>", unsafe_allow_html=True)
        st.markdown("<div class='ed-h2'>Ask Trio anything about Formula 1.</div>", unsafe_allow_html=True)
        st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)

        # Single right-side sticky Trio column alongside the full conversation thread
        chat_col, trio_rail_col = st.columns([7.1, 1.9], gap="medium")

        with trio_rail_col:
            last_msg = st.session_state.chat_history[-1]
            is_q_blush = last_msg.get("type") in ("out_of_scope", "clarification")
            trio_rail_slot = st.empty()
            _render_trio_rail(
                trio_rail_slot,
                generating=False,
                talk_briefly=just_replied and not is_q_blush,
                blush_question=is_q_blush,
                pip=None,
                height_px=176,
            )

        with chat_col:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(
                        clean_html(f"""
<div class="ed-user-row">
<div class="ed-user-bubble">
<div class="ed-user-kicker">YOU</div>
<div class="ed-user-text">{html.escape(str(msg["content"]))}</div>
</div>
</div>
"""),
                        unsafe_allow_html=True,
                    )
                    continue

                if msg["type"] == "clarification":
                    st.markdown("<div class='ed-trio-meta'>CLARIFICATION</div>", unsafe_allow_html=True)
                    st.warning(msg["content"])
                elif msg["type"] == "out_of_scope":
                    # Section 5.4: Out-of-domain refusal with NO retrieval trace
                    st.markdown("<div class='ed-trio-meta'>OUT OF SCOPE</div>", unsafe_allow_html=True)
                    st.info(msg["content"])
                elif msg["type"] == "in_domain":
                    intent_label = str(msg["intent"]).replace("_", " ").upper()
                    st.markdown(
                        f"<div class='ed-trio-meta'>RESPONSE · {html.escape(intent_label)}</div>",
                        unsafe_allow_html=True,
                    )
                    col_a, col_b = st.columns(2, gap="large")
                    turn_q = msg.get("question", "")
                    turn_mode = msg.get("prompt_style", prompt_style)
                    with col_a:
                        st.markdown(
                            f"<div class='ed-model-col-a'>"
                            f"<div class='ed-model-head'>MODEL A · {html.escape(msg['resp_a'].model_id)}</div>",
                            unsafe_allow_html=True,
                        )
                        if msg["resp_a"].error_banner:
                            st.error(msg["resp_a"].error_banner)
                        st.write(msg["resp_a"].answer)
                        _render_model_telemetry(msg["resp_a"], msg["trace"].rows, turn_q, turn_mode)
                        st.markdown("</div>", unsafe_allow_html=True)
                    with col_b:
                        st.markdown(
                            f"<div class='ed-model-head'>MODEL B · {html.escape(msg['resp_b'].model_id)}</div>",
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

                st.markdown("<div class='ed-turn-sep'></div>", unsafe_allow_html=True)

            live_user_slot = st.empty()

    def _show_live_generating_state(prompt_text: str) -> None:
        """Display the user prompt + single right-side Trio talking with RPG bouncing '...' bubble."""
        user_bubble_html = clean_html(f"""
<div class="ed-user-row">
<div class="ed-user-bubble">
<div class="ed-user-kicker">YOU</div>
<div class="ed-user-text">{html.escape(prompt_text)}</div>
</div>
</div>
""")
        if trio_rail_slot is not None:
            if live_user_slot is not None:
                live_user_slot.markdown(user_bubble_html, unsafe_allow_html=True)
            _render_trio_rail(trio_rail_slot, generating=True, height_px=176)
        else:
            # First turn: clear landing hero first so there is STILL only ONE Trio on screen!
            if hero_slot is not None:
                hero_slot.empty()
            if live_first_turn_slot is not None:
                with live_first_turn_slot.container():
                    st.markdown("<span class='ed-label'>VIEW 01 · SYMBOLIC GRAPH-RAG</span>", unsafe_allow_html=True)
                    st.markdown("<div class='ed-h2'>Ask Trio anything about Formula 1.</div>", unsafe_allow_html=True)
                    st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)
                    gen_left, gen_right = st.columns([7.1, 1.9], gap="medium")
                    with gen_left:
                        st.markdown(user_bubble_html, unsafe_allow_html=True)
                    with gen_right:
                        _render_trio_rail(st.empty(), generating=True, height_px=176)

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
                st.session_state.trio_just_replied = True
                st.rerun()
            missing_prompt = cache.check_missing_entities(resolved["intent"], resolved["entities"])
            if missing_prompt:
                st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": missing_prompt})
                st.session_state.trio_just_replied = True
                st.rerun()
            if resolved["intent"] == "podium_prediction":
                _prefill_prediction_view(resolved["entities"], resolved.get("pre_race_overrides"))
                st.rerun()
            _show_live_generating_state(user_input)
            turn_record = run_kg_turn(resolved["question"], resolved["intent"], resolved["entities"])
            st.session_state.chat_history.append(turn_record)
            st.session_state.trio_just_replied = True
            st.rerun()

        # Step B: Entity Extraction + Intent Classification
        extraction = extractor.extract(user_input)
        if classifier_choice == "Neural Embeddings":
            clf = neural_clf
        elif classifier_choice == "LLM Classifier":
            clf = llm_clf
        else:
            clf = rule_clf
        intent_res = clf.classify(user_input, cached_intent=cache.last_intent, extracted_entities=extraction.entities)

        # Step C: Handle uncertain intent (ask user to rephrase rather than guessing)
        if intent_res.needs_rephrase:
            clarify_msg = (
                "I'm not completely sure which type of Formula 1 question you're asking. "
                "Could you rephrase it (for example, asking about driver stats, constructor reliability, "
                "head-to-head results, qualifying, pit stops, or a podium prediction)?"
            )
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
            st.session_state.trio_just_replied = True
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
            st.session_state.trio_just_replied = True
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
            st.session_state.trio_just_replied = True
            st.rerun()

        # Step F: Merge entities with session cache
        active_entities = cache.update_from_turn(
            intent_res.intent,
            extraction,
            intent_res.is_followup,
            user_text=user_input,
        )

        # Step F1: one message holding two questions would extract entities from both
        # halves and filter one template on all of them, which can never match.
        compound = cache.check_compound_question(user_input)
        if compound:
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": compound})
            st.session_state.trio_just_replied = True
            st.rerun()

        # Step F2: "What about after?" names a new time window but no year, so the cached
        # window would survive and the previous question would be answered again.
        dangling_time = cache.check_dangling_time_reference(user_input)
        if dangling_time:
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": dangling_time})
            st.session_state.trio_just_replied = True
            st.rerun()

        # Step G: Check missing required entities
        missing_prompt = cache.check_missing_entities(intent_res.intent, active_entities)
        if missing_prompt:
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": missing_prompt})
            st.session_state.trio_just_replied = True
            st.rerun()

        # Step H: Route podium_prediction intent -> pre-fill Prediction View and switch!
        if intent_res.intent == "podium_prediction":
            _prefill_prediction_view(active_entities, extraction.pre_race_overrides)
            st.rerun()

        # Step I: Execute parameterised Cypher + generate side-by-side LLM answers
        _show_live_generating_state(user_input)
        turn_record = run_kg_turn(user_input, intent_res.intent, active_entities)
        st.session_state.chat_history.append(turn_record)
        st.session_state.trio_just_replied = True
        st.rerun()


# ===========================================================================
# VIEW 2: PODIUM PREDICTION & EXPLAINER VIEW
# ===========================================================================
else:
    st.markdown("<span class='ed-label'>VIEW 02 · MILESTONE 1 STATISTICAL MODEL & LIVE XAI</span>", unsafe_allow_html=True)
    st.markdown("<div class='ed-h2'>Podium prediction explainer.</div>", unsafe_allow_html=True)

    # Single sticky right-side Trio rail for the entire Prediction View
    v2_main_col, v2_trio_col = st.columns([7.2, 1.8], gap="medium")
    with v2_trio_col:
        v2_trio_slot = st.empty()
        _render_trio_rail(
            v2_trio_slot,
            generating=False,
            talk_briefly=False,
            pip="apple",
            height_px=164,
        )

    with v2_main_col:
        # Quick Test Preset Selector
        pcol1, pcol2 = st.columns([3, 1])
        with pcol1:
            preset_choice = st.selectbox("Quick Test Presets", list(PREDICTION_PRESETS.keys()), index=0)
        with pcol2:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("Load preset", width="stretch"):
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

        st.markdown(
            f"<div class='ed-ledger'>"
            f"<span>TARGET <strong>{html.escape(str(meta.get('driver_name', 'Driver')))}</strong></span>"
            f"<span>ENTRY <strong>{html.escape(str(meta.get('race_label', 'Custom Pre-Race Input')))}</strong></span>"
            f"<span><span class='px-dot px-dot-gray'></span>DEFAULTED FIELDS SHOWN IN GRAY (#E6E6E2) · EDITABLE</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Section 4.a.1 compliance: visibly gray defaulted inputs (#E6E6E2 fill, 1px dashed #5C5C5C border, #5C5C5C text)
        aria_css_rules = []
        for fname in defaulted_fields:
            if fname in FEATURE_SPECS:
                sp = FEATURE_SPECS[fname]
                lbl_str = f"{sp.label} [{sp.min_val:g}..{sp.max_val:g}]".replace('"', '\\"')
                aria_css_rules.append(
                    f'.stTextInput input[aria-label="{lbl_str}"] '
                    f'{{ background-color: #E6E6E2 !important; color: #5C5C5C !important; border: 1px dashed #5C5C5C !important; }}'
                )
        aria_css_block = "\n        ".join(aria_css_rules)

        st.markdown(
            clean_html(f"""
<style>
div[data-testid="stElementContainer"]:has(.defaulted-tag) + div[data-testid="stElementContainer"] input,
div[data-testid="stElementContainer"]:has(.defaulted-tag) + div[data-testid="stElementContainer"] div[data-baseweb="select"] > div,
div.element-container:has(.defaulted-tag) + div.element-container input,
div.element-container:has(.defaulted-tag) + div.element-container div[data-baseweb="select"] > div {{
    background-color: #E6E6E2 !important;
    color: #5C5C5C !important;
    border: 1px dashed #5C5C5C !important;
}}
{aria_css_block}
</style>
"""),
            unsafe_allow_html=True,
        )

        with st.form("podium_prediction_form", border=False):
            raw_form_inputs: dict[str, str] = {}
            supplied_map = meta.get("supplied_source", {})
            for group_name, group_cols in FEATURE_GROUPS.items():
                st.markdown(f"<div class='ed-section-head'>{group_name.upper()} FEATURES</div>", unsafe_allow_html=True)
                cols = st.columns(3)
                for idx, fname in enumerate(group_cols):
                    spec = FEATURE_SPECS[fname]
                    with cols[idx % 3]:
                        is_def = fname in defaulted_fields
                        if is_def:
                            st.markdown(
                                f"<span class='defaulted-tag'>DEFAULT · {html.escape(spec.unit)}</span>",
                                unsafe_allow_html=True,
                            )
                        else:
                            src_tag = "CHAT" if supplied_map.get(fname) == "from_chat" else "RESOLVED"
                            st.markdown(
                                f"<span class='supplied-tag'>{src_tag} · {html.escape(spec.unit)}</span>",
                                unsafe_allow_html=True,
                            )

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

            st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Predict podium & explain", type="primary", width="stretch")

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
                _render_trio_rail(v2_trio_slot, generating=True, pip="apple", height_px=164)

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
                    # Section 4.c: a defaulted value is not a fact about this race, so it
                    # is labelled inside the feature data the model receives.
                    defaulted_features=st.session_state.get("pred_defaulted", set()),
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
                    max_tokens=900,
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
                _render_trio_rail(v2_trio_slot, generating=False, talk_briefly=True, pip="apple", height_px=164)

        # Display Prediction Metrics + Dual XAI Tabs + Consensus Ledger + Pre-Race Leakage Audit
        if st.session_state.pred_output is not None:
            out = st.session_state.pred_output
            prev_prob = st.session_state.pred_prev_prob
            st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            if prev_prob is not None:
                delta_pp = (out.probability - prev_prob) * 100.0
                delta_str = f"Δ {delta_pp:+.1f} pp vs prior (τ = {out.threshold:.1%})"
            else:
                delta_str = f"Milestone 1 τ = {out.threshold:.1%}"
            m1.metric("Podium probability score", f"{out.probability:.1%}", delta_str)
            m2.metric("Predicted class", "PODIUM (TOP 3)" if out.predicted_podium else "OUTSIDE TOP 3")
            actual_pos = meta.get("actual_finish")
            m3.metric(
                "Actual finish (historical)",
                f"P{actual_pos} ({meta.get('actual_status')})" if actual_pos is not None else "Unknown / Future",
            )

            # The scored race may be one the Milestone 1 model already learned from, in
            # which case the prediction is not a fair test of accuracy.  Predicting it is
            # allowed; it is only flagged.
            _race_iso = meta.get("race_date_iso")
            _race_year = int(_race_iso[:4]) if _race_iso and _race_iso[:4].isdigit() else None
            if _race_year is not None:
                if _race_year <= TRAIN_END:
                    st.warning(
                        f"This race is from {_race_year}, inside the Milestone 1 **training** "
                        f"period (<= {TRAIN_END}). The model fitted on this result, so the "
                        f"prediction is not a fair test of its accuracy."
                    )
                elif _race_year <= VALIDATION_END:
                    st.warning(
                        f"This race is from {_race_year}, inside the Milestone 1 **validation** "
                        f"period ({TRAIN_END + 1}-{VALIDATION_END}). The model was not fitted on "
                        f"it, but these races chose the model and the {out.threshold:.3f} "
                        f"threshold, so the prediction is still not an unseen test."
                    )

            # Cross-Method XAI Consensus Inline Ledger (SHAP ∩ LIME)
            consensus = out.xai_consensus or compute_xai_consensus(
                out.top_positive_shap, out.top_negative_shap, out.lime_contributions, k=3
            )
            shared_str = ", ".join(consensus.get("shared_features", [])) or "none"
            agree_n = consensus.get("agree_count", 0)
            agree_k = consensus.get("k", 3)
            cons_dot = "px-dot-steel" if agree_n >= 2 else ("px-dot-gray" if agree_n == 1 else "px-dot-rust")
            st.markdown(
                f"<div class='ed-ledger'>"
                f"<span><span class='px-dot {cons_dot}'></span><strong>XAI CONSENSUS: {agree_n}/{agree_k} TOP FEATURES AGREE (SHAP ∩ LIME)</strong></span>"
                f"<span>OVERLAP <strong>{html.escape(shared_str)}</strong></span>"
                f"<span>SHAP TOP-3 <strong>{html.escape(', '.join(consensus.get('shap_top', [])))}</strong></span>"
                f"<span>LIME TOP-3 <strong>{html.escape(', '.join(consensus.get('lime_top', [])))}</strong></span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            left_plot, right_text = st.columns([1.15, 1], gap="large")
            with left_plot:
                st.markdown("<span class='ed-label'>LIVE LOCAL EXPLANATION · SHAP & LIME</span>", unsafe_allow_html=True)
                tab_shap, tab_lime = st.tabs(["SHAP Plot", "LIME Plot"])
                with tab_shap:
                    render_mpl_figure(out.shap_figure, facecolor="#F7F7F5", dpi=150)
                with tab_lime:
                    if out.lime_figure is not None:
                        render_mpl_figure(out.lime_figure, facecolor="#F7F7F5", dpi=150)
                    with st.expander("View live LIME weights table"):
                        st.dataframe(pd.DataFrame(out.lime_contributions), width="stretch", hide_index=True)

            with right_text:
                st.markdown("<span class='ed-label'>PLAIN-LANGUAGE F1 FAN EXPLANATION</span>", unsafe_allow_html=True)
                if st.session_state.pred_llm_error:
                    st.error(st.session_state.pred_llm_error)
                st.write(st.session_state.pred_llm_text)

                # Strictly Pre-Race KG Context Ledger + Leakage-Audit Stamp
                race_date_iso = meta.get("race_date_iso")
                prerace_ctx = st.session_state.pred_prerace_facts or {}
                if race_date_iso:
                    audit_clause = f"WHERE r.date < date('{race_date_iso}')"
                    audit_dot, audit_status = "px-dot-steel", "ZERO POST-RACE ROWS PERMITTED"
                else:
                    audit_clause = "NO HISTORICAL RACE DATE BOUND"
                    audit_dot, audit_status = "px-dot-gray", "ZERO POST-RACE ROWS QUERIED"

                st.markdown(
                    f"<div class='ed-ledger'>"
                    f"<span><span class='px-dot {audit_dot}'></span><strong>PRE-RACE LEAKAGE AUDIT</strong></span>"
                    f"<span><code>{html.escape(audit_clause)}</code></span>"
                    f"<span>{audit_status}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if any(prerace_ctx.values()):
                    if prerace_ctx.get("driver_circuit_history"):
                        st.markdown("<span class='ed-label'>DRIVER PRIOR HISTORY AT CIRCUIT</span>", unsafe_allow_html=True)
                        st.json(prerace_ctx["driver_circuit_history"])
                    if prerace_ctx.get("constructor_recent_reliability"):
                        st.markdown("<span class='ed-label'>CONSTRUCTOR RECENT RELIABILITY (LAST 20 ENTRIES)</span>", unsafe_allow_html=True)
                        st.json(prerace_ctx["constructor_recent_reliability"])
                else:
                    st.caption(
                        "No prior circuit/constructor KG facts retrieved for this entry (custom scenario or Neo4j offline); "
                        "zero post-race data ever enters the explanation prompt."
                    )

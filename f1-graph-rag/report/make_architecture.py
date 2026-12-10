"""
Generates the Milestone 3 system-architecture diagram in a crisp monochrome
Swiss-technical / vintage telemetry schematic style.

    python report/make_architecture.py   ->   report/figures/architecture.png

Shows the pipeline the brief asks for - preprocessing, retrieval, language
model, interface - plus the separate prediction path, and makes clear that both
paths are grounded by the same Milestone 2 graph.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"

FIG_W, FIG_H = 15.2, 9.6          # inches
PT_PER_IN = 72.0
TITLE_PT, BODY_PT = 10.6, 8.2
LEAD = 1.46


def pt2y(pt: float) -> float:
    return (pt / PT_PER_IN) / FIG_H


BODY_H = pt2y(BODY_PT * LEAD)
TITLE_H = pt2y(TITLE_PT * LEAD)
PAD_TOP, PAD_BOT = pt2y(9), pt2y(7)

PAPER = "#F7F7F5"
INK = "#181818"
GRAPHITE = "#5C5C5C"
MUTED_BG = "#E6E6E2"
WHITE = "#FFFFFF"
STEEL = "#5E7291"
RUST = "#B04A3A"

# style -> (facecolor, edgecolor, textcolor, linewidth, shadow)
STYLES = {
    "input":     (WHITE,    INK,      INK,   2.0, True),
    "core":      (INK,      INK,      WHITE, 2.0, True),
    "secondary": (GRAPHITE, INK,      WHITE, 1.8, True),
    "process":   (WHITE,    INK,      INK,   1.8, True),
    "store":     (MUTED_BG, INK,      INK,   1.8, False),
    "refuse":    (WHITE,    RUST,     RUST,  2.0, False),
    "predict":   (WHITE,    STEEL,    INK,   2.0, True),
    "ui":        (INK,      INK,      WHITE, 2.2, True),
}


def box_height(lines: int) -> float:
    return PAD_TOP + TITLE_H + pt2y(3) + lines * BODY_H + PAD_BOT


def box(ax, x, y, w, title, lines, kind):
    """Draw a sharp rectangular schematic block with optional hard-edge offset shadow."""
    h = box_height(len(lines))
    bottom = y - h
    fc, ec, tc, lw, has_shadow = STYLES[kind]

    if has_shadow:
        ax.add_patch(Rectangle(
            (x + 0.0045, bottom - 0.0055), w, h,
            facecolor=INK if fc != INK else "#B8B8B2",
            edgecolor="none",
            zorder=1,
        ))

    ax.add_patch(Rectangle(
        (x, bottom), w, h,
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
    ))

    ty = y - PAD_TOP - TITLE_H * 0.78
    ax.text(
        x + w / 2, ty, title.upper(),
        ha="center", va="center",
        fontsize=TITLE_PT, fontweight="bold", fontfamily="monospace",
        color=tc, zorder=3,
    )
    body_color = tc if tc == WHITE else (RUST if kind == "refuse" else INK)
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            ty - TITLE_H * 0.5 - pt2y(3) - (i + 0.5) * BODY_H,
            line,
            ha="center", va="center",
            fontsize=BODY_PT, fontfamily="monospace",
            color=body_color, zorder=3,
        )
    return h, x + w / 2, bottom


def ortho_arrow(ax, pts, color=INK, lw=1.7, ls="-"):
    """Draw a crisp orthogonal polyline ending in a sharp arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, zorder=4, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls, zorder=4,
        shrinkA=0, shrinkB=2,
    ))


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    # Inverted monochrome technical masthead strip
    ax.add_patch(Rectangle((0.020, 0.935), 0.960, 0.052, facecolor=INK, edgecolor=INK, linewidth=2.0, zorder=2))
    ax.text(
        0.5, 0.968,
        "F1 GRAPH-RAG // SYMBOLIC + STATISTICAL TELEMETRY ARCHITECTURE",
        ha="center", va="center",
        fontsize=13.5, fontweight="bold", fontfamily="monospace", color=WHITE, zorder=3,
    )
    ax.text(
        0.5, 0.945,
        "The Milestone 2 knowledge graph and Milestone 1 podium model supply every fact; the LLM supplies only prose.",
        ha="center", va="center",
        fontsize=8.6, style="italic", color="#D8D8D2", zorder=3,
    )

    TOP = 0.895
    # ---------------- Row 1: Symbolic Graph-RAG QA pipeline ---------------
    h1, cx_in, b_in = box(ax, 0.020, TOP - 0.030, 0.170, "0  User Query", [
        '"How many wins did', 'Hamilton have at', 'Silverstone pre-2020?"',
    ], "input")

    h2, cx_1a, b_1a = box(ax, 0.220, TOP, 0.215, "1a  Intent Classifier", [
        "LLM qwen3.8-27b (deployed)", "Rule-based fallback / neural top-2",
        "10 intents + follow-ups", "No sim-only OOD refusal",
    ], "process")

    h3, cx_rt, b_rt = box(ax, 0.475, TOP, 0.220, "2  Graph Retrieval", [
        "~17 parameterised Cypher", "templates by intent",
        "Aggregation or LIMIT", "LLM never writes Cypher",
    ], "core")

    h4, cx_llm, b_llm = box(ax, 0.735, TOP, 0.220, "3  LLM Grounding", [
        "Persona / Context / Task", "Zero-Shot (deployed)",
        "4 Groq models compared", 'Fallback: "API connection', 'error" + row reading',
    ], "core")

    # ---------------- Row 2: Entities, Neo4j KG, JSONL Log ----------------
    R2 = b_1a - 0.055
    h5, cx_1b, b_1b = box(ax, 0.220, R2, 0.215, "1b  Entity & Cache", [
        "CSV drivers/teams/tracks", "Decades + ambiguity ask",
        "Session entity cache", "OOD preserves cache",
    ], "process")

    h6, cx_kg, b_kg = box(ax, 0.475, R2, 0.220, "Neo4j Knowledge Graph", [
        "Milestone 2 unchanged", "51,113 nodes · 9 labels",
        "163,510 relationships", "Read-only schema check",
    ], "secondary")

    h7, cx_log, b_log = box(ax, 0.735, R2, 0.220, "Turn Log (JSONL)", [
        "intent, entities, Cypher", "rows, prompt, answer",
        "model, latency, tokens", "sidebar log inspector",
    ], "store")

    # ---------------- Out-of-scope refusal branch -------------------------
    R3 = b_1b - 0.045
    h8, cx_oos, b_oos = box(ax, 0.220, R3, 0.215, "Out-of-Scope Refusal", [
        "No Cypher executed", "No retrieval trace shown",
    ], "refuse")

    # ---------------- Row 3: Statistical Podium Prediction Path -----------
    R4 = 0.295
    h9, cx_f, b_f = box(ax, 0.020, R4, 0.215, "4a  Pre-Race Features", [
        "24 features from M1 CSVs", "shift(1) rolling form",
        "merge_asof exact=False", "Strict input validation",
    ], "predict")

    h10, cx_m, b_m = box(ax, 0.262, R4, 0.205, "4b  Saved M1 Model", [
        "HistGradientBoosting", "Imputer + StandardScaler",
        "Loaded via joblib.load", "M1 threshold = 0.809",
    ], "core")

    h11, cx_e, b_e = box(ax, 0.494, R4, 0.205, "4c  Live XAI (SHAP+LIME)", [
        "TreeExplainer SHAP", "Tabular LIME weights",
        "SHAP ∩ LIME consensus", "Pre-race KG date guard",
    ], "predict")

    h12, cx_ep, b_ep = box(ax, 0.726, R4, 0.229, "Explainer Prompt", [
        "Plain F1 fan English", "UP / DOWN feature shifts",
        "Strict non-causal rule", "Structured API fallback",
    ], "secondary")

    # ---------------- Row 4: Streamlit Interface --------------------------
    R5 = min(b_f, b_m, b_e, b_ep) - 0.045
    h13, cx_ui, b_ui = box(ax, 0.060, R5, 0.880, "5  Streamlit Telemetry Interface (2 Views)", [
        "Chat View:  Model A vs B comparison  |  telemetry & numeric agreement  |  pipeline stepper  |  monochrome subgraph + tables",
        "Prediction View:  presets & gray defaulted fields  |  P(podium) + delta  |  SHAP/LIME tabs + consensus  |  pre-race KG audit",
    ], "ui")

    # ---------------- Crisp Orthogonal Arrows -----------------------------
    y_in = TOP - 0.030 - h1 / 2
    ortho_arrow(ax, [(0.190, y_in), (0.220, y_in)], INK)                                  # 0 -> 1a
    ortho_arrow(ax, [(cx_1a, b_1a), (cx_1a, R2)], INK)                                    # 1a -> 1b
    ortho_arrow(ax, [(0.435, R2 - h5 * 0.40), (0.455, R2 - h5 * 0.40),
                     (0.455, TOP - h3 * 0.55), (0.475, TOP - h3 * 0.55)], INK)            # 1b -> 2
    ortho_arrow(ax, [(cx_rt - 0.025, b_rt), (cx_kg - 0.025, R2)], INK)                    # 2 -> KG
    ortho_arrow(ax, [(cx_kg + 0.025, R2), (cx_rt + 0.025, b_rt)], INK)                    # KG -> 2
    ax.text(cx_rt + 0.070, (b_rt + R2) / 2, "rows + subgraph", ha="center", va="center",
            fontsize=7.6, style="italic", color=GRAPHITE)

    ortho_arrow(ax, [(0.695, TOP - h3 / 2), (0.735, TOP - h3 / 2)], INK)                  # 2 -> 3
    ortho_arrow(ax, [(cx_1b, b_1b), (cx_1b, R3)], RUST)                                   # 1b -> OOD
    ortho_arrow(ax, [(cx_llm, b_llm), (cx_log, R2)], GRAPHITE, lw=1.4, ls=":")            # 3 -> log
    ortho_arrow(ax, [(0.955, TOP - h4 * 0.55), (0.978, TOP - h4 * 0.55),
                     (0.978, R5 - h13 * 0.35), (0.940, R5 - h13 * 0.35)], INK, lw=1.5)    # 3 -> UI

    # Prediction branch off 1b -> 4a -> 4b -> 4c -> Explainer -> UI
    ortho_arrow(ax, [(0.220, R2 - h5 * 0.55), (0.125, R2 - h5 * 0.55), (0.125, R4)], STEEL, lw=1.8)
    ax.text(0.118, (R2 - h5 * 0.55 + R4) / 2, "podium_prediction\nintent",
            ha="right", va="center", fontsize=7.8, style="italic", color=STEEL, fontweight="bold")
    ortho_arrow(ax, [(0.235, R4 - h9 / 2), (0.262, R4 - h10 / 2)], STEEL, lw=1.7)
    ortho_arrow(ax, [(0.467, R4 - h10 / 2), (0.494, R4 - h11 / 2)], STEEL, lw=1.7)
    ortho_arrow(ax, [(0.699, R4 - h11 / 2), (0.726, R4 - h12 / 2)], STEEL, lw=1.7)
    ortho_arrow(ax, [(cx_m, b_m), (cx_m, R5)], INK, lw=1.5)
    ortho_arrow(ax, [(cx_ep, b_ep), (cx_ep, R5)], INK, lw=1.5)

    # Pre-race KG grounding into 4c (dashed steel line)
    ortho_arrow(ax, [(cx_kg, b_kg), (cx_kg, R4)], STEEL, lw=1.6, ls="--")
    ax.text(cx_kg + 0.012, (b_kg + R4) / 2,
            "strictly pre-race KG facts\nWHERE r.date < date($raceDate)",
            ha="left", va="center", fontsize=7.5, style="italic", color=STEEL)

    ax.text(
        0.5, b_ui - 0.024,
        "SOLID: PRIMARY PIPELINE FLOW   |   DASHED: PRE-RACE KG GROUNDING (NO LEAKAGE)   |   DOTTED: JSONL TELEMETRY LOGGING",
        ha="center", va="top", fontsize=7.8, fontfamily="monospace", color=GRAPHITE,
    )

    fig.savefig(OUT, dpi=190, bbox_inches="tight", facecolor=PAPER)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

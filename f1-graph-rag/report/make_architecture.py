"""
Generates the Milestone 3 system-architecture diagram.

    python report/make_architecture.py   ->   report/figures/architecture.png

Shows the pipeline the brief asks for - preprocessing, retrieval, language
model, interface - plus the separate prediction path, and makes clear that both
paths are grounded by the same Milestone 2 graph.

Layout note: box heights are derived from the line count and the font size
converted into axes units, so text can never overflow its box.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"

FIG_W, FIG_H = 15.0, 9.4          # inches
PT_PER_IN = 72.0
TITLE_PT, BODY_PT = 11.0, 8.3
LEAD = 1.45                        # line height as a multiple of font size

# axes-unit helpers (axes span 0..1 over FIG_H inches vertically)
def pt2y(pt: float) -> float:
    return (pt / PT_PER_IN) / FIG_H

BODY_H = pt2y(BODY_PT * LEAD)      # one body line
TITLE_H = pt2y(TITLE_PT * LEAD)
PAD_TOP, PAD_BOT = pt2y(9), pt2y(7)

INK, MUTED = "#1A1A1A", "#6B6B6B"
FACE = {
    "input": "#E8EEF7", "nlu": "#CBDCF2", "retrieval": "#BBD9C8",
    "llm": "#F3DEBF", "predict": "#E6D4EC", "ui": "#DCDCE4",
    "store": "#EFEFEF", "refuse": "#F5D5D5",
}
EDGE = {
    "input": "#7C98BF", "nlu": "#5C84BD", "retrieval": "#4F8E6C",
    "llm": "#C09244", "predict": "#9A6FAE", "ui": "#8A8A99",
    "store": "#9A9A9A", "refuse": "#C06A6A",
}


def box_height(lines: int) -> float:
    """Exact height needed for a title plus `lines` body lines."""
    return PAD_TOP + TITLE_H + pt2y(3) + lines * BODY_H + PAD_BOT


def box(ax, x, y, w, title, lines, kind):
    """Draw a box whose TOP edge is at y; returns (height, centre_x, bottom_y)."""
    h = box_height(len(lines))
    bottom = y - h
    ax.add_patch(FancyBboxPatch(
        (x, bottom), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
        linewidth=1.5, edgecolor=EDGE[kind], facecolor=FACE[kind], zorder=2))
    ty = y - PAD_TOP - TITLE_H * 0.78
    ax.text(x + w / 2, ty, title, ha="center", va="center",
            fontsize=TITLE_PT, fontweight="bold", color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, ty - TITLE_H * 0.5 - pt2y(3) - (i + 0.5) * BODY_H, line,
                ha="center", va="center", fontsize=BODY_PT, color=INK, zorder=3)
    return h, x + w / 2, bottom


def arrow(ax, p1, p2, color, rad=0.0, lw=1.7, ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=14, linewidth=lw, color=color,
        linestyle=ls, zorder=4, connectionstyle=f"arc3,rad={rad}",
        shrinkA=3, shrinkB=3))


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.985, "Formula 1 Graph-RAG Assistant — System Architecture",
            ha="center", va="top", fontsize=15.5, fontweight="bold", color=INK)
    ax.text(0.5, 0.950,
            "The knowledge graph and the podium model supply every fact. "
            "The language model only turns those facts into sentences.",
            ha="center", va="top", fontsize=9.6, color=MUTED, style="italic")

    TOP = 0.905
    # ---------------- row 1: the question-answering pipeline -------------
    h1, cx_in, b_in = box(ax, 0.020, TOP - 0.035, 0.165, "User message", [
        '"How many wins did Hamilton', 'have at Silverstone', 'before 2020?"'], "input")

    h2, cx_1a, b_1a = box(ax, 0.215, TOP, 0.215, "1a  Intent classification", [
        "Rule-based: keywords +", "paraphrase patterns",
        "Neural: MiniLM-L6-v2,", "min-score + margin",
        "10 intents"], "nlu")

    h3, cx_rt, b_rt = box(ax, 0.470, TOP, 0.215, "2  Graph retrieval", [
        "~17 parameterised Cypher", "templates, routed by intent",
        "LIMIT or aggregation on each", "The LLM never writes Cypher"], "retrieval")

    h4, cx_llm, b_llm = box(ax, 0.725, TOP, 0.215, "3  LLM layer", [
        "Persona / Context / Task", "zero-shot and few-shot",
        "4 models compared", 'fallback: row reading +', '"API connection error"'], "llm")

    # ---------------- row 2: entities, graph store, log ------------------
    R2 = b_1a - 0.045
    h5, cx_1b, b_1b = box(ax, 0.215, R2, 0.215, "1b  Entity extraction", [
        "driver / constructor / circuit", "race / season / year range",
        "aliases + ambiguity checks", "session cache for follow-ups"], "nlu")

    h6, cx_kg, b_kg = box(ax, 0.470, R2, 0.215, "Neo4j knowledge graph", [
        "Milestone 2 schema, unchanged", "51,113 nodes",
        "163,510 relationships"], "store")

    h7, cx_log, b_log = box(ax, 0.725, R2, 0.215, "Turn log (JSONL)", [
        "message, intent, entities,", "template, Cypher, rows,",
        "prompt, answer, model,", "latency, tokens"], "store")

    # ---------------- out-of-scope branch --------------------------------
    R3 = b_1b - 0.040
    h8, cx_oos, b_oos = box(ax, 0.215, R3, 0.215, "Out of scope", [
        "refusal, no retrieval trace,", "no Cypher executed"], "refuse")

    # ---------------- row 3: the prediction path -------------------------
    R4 = 0.300
    h9, cx_f, b_f = box(ax, 0.020, R4, 0.215, "4a  Pre-race features", [
        "built from the Milestone 1 CSVs,", "not from the graph (standings",
        "are not in the schema)", "same leakage rules: shift(1),",
        "merge_asof exact matches off"], "predict")

    h10, cx_m, b_m = box(ax, 0.258, R4, 0.200, "4b  Saved M1 model", [
        "HistGradientBoosting +", "SimpleImputer + StandardScaler",
        "loaded from .joblib, never refit", "threshold 0.809, from M1"], "predict")

    h11, cx_e, b_e = box(ax, 0.481, R4, 0.200, "4c  Local explanation", [
        "SHAP (TreeExplainer)", "LIME (tabular)",
        "global SHAP from M1", "pre-race graph facts"], "predict")

    h12, cx_ep, b_ep = box(ax, 0.704, R4, 0.215, "Explanation prompt", [
        "which features pushed up,", "which pushed down, by how much",
        "no causal claims,", "nothing invented"], "llm")

    # ---------------- interface ------------------------------------------
    R5 = min(b_f, b_m, b_e, b_ep) - 0.045
    h13, cx_ui, b_ui = box(ax, 0.140, R5, 0.700, "5  Streamlit interface", [
        "Chat view:  two-model comparison  |  retrieval trace  |  subgraph drawing + node/edge tables  |  entity cache",
        "Prediction view:  validated feature form  |  probability + class  |  SHAP plot beside the written explanation"], "ui")

    # ---------------- arrows ----------------------------------------------
    y1 = TOP - 0.035 - h1 / 2
    arrow(ax, (0.185, y1), (0.215, TOP - h2 / 2), EDGE["input"])
    arrow(ax, (cx_1a, b_1a), (cx_1a, R2), EDGE["nlu"])                      # 1a -> 1b
    arrow(ax, (0.430, R2 - h5 * 0.35), (0.470, TOP - h3 * 0.72), EDGE["retrieval"], rad=-0.22)
    arrow(ax, (cx_rt - 0.022, b_rt), (cx_kg - 0.022, R2), EDGE["retrieval"])  # retrieval -> graph
    arrow(ax, (cx_kg + 0.022, R2), (cx_rt + 0.022, b_rt), EDGE["retrieval"])  # graph -> rows
    arrow(ax, (0.685, TOP - h3 / 2), (0.725, TOP - h4 / 2), EDGE["llm"])
    arrow(ax, (cx_1b, b_1b), (cx_1b, R3), EDGE["refuse"])
    arrow(ax, (cx_llm, b_llm), (cx_log, R2), EDGE["store"], ls=":", lw=1.4)
    # Route this down the right-hand margin so it does not cross 4c / the
    # explanation prompt.
    arrow(ax, (0.940, b_log), (0.843, R5), EDGE["ui"], rad=-0.32, lw=1.4)

    # prediction branch off the classifier
    arrow(ax, (0.215, R2 - h5 * 0.60), (0.128, R4), EDGE["predict"], rad=0.20)
    ax.text(0.085, (R2 - h5 * 0.60 + R4) / 2 + 0.015, "podium-prediction\nintent",
            ha="center", va="center", fontsize=8.2, color=EDGE["predict"], fontweight="bold")
    arrow(ax, (0.235, R4 - h9 / 2), (0.258, R4 - h10 / 2), EDGE["predict"])
    arrow(ax, (0.458, R4 - h10 / 2), (0.481, R4 - h11 / 2), EDGE["predict"])
    arrow(ax, (0.681, R4 - h11 / 2), (0.704, R4 - h12 / 2), EDGE["predict"])
    arrow(ax, (cx_ep, b_ep), (0.700, R5), EDGE["predict"], rad=0.08)
    arrow(ax, (cx_m, b_m), (0.300, R5), EDGE["predict"])

    # the same graph grounds the explanation
    arrow(ax, (cx_kg, b_kg), (cx_e, R4), EDGE["retrieval"], rad=0.16, ls="--", lw=1.4)
    ax.text(0.625, (b_kg + R4) / 2, "pre-race facts,\nsame templates,\nraces strictly before",
            ha="center", va="center", fontsize=7.8, color=EDGE["retrieval"], style="italic")

    ax.text(0.5, b_ui - 0.030,
            "Solid: request flow.     Dashed: the same graph grounding the prediction explanation.     Dotted: logging.",
            ha="center", va="top", fontsize=8.6, color=MUTED)

    fig.savefig(OUT, dpi=185, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

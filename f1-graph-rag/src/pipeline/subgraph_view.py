# src/pipeline/subgraph_view.py
from __future__ import annotations

import html
import io
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.patches import FancyArrowPatch

from src.graph.neo4j_client import RetrievalResult

# Column assignment for deterministic 4-column Swiss-technical schematic layout
COL_ANCHORS = 0
COL_RACES = 1
COL_FACTS = 2
COL_DRIVERS = 3

COLUMN_X = {
    COL_ANCHORS: 0.09,
    COL_RACES: 0.34,
    COL_FACTS: 0.64,
    COL_DRIVERS: 0.91,
}

COLUMN_HEADERS = {
    COL_ANCHORS: "CONTEXT / ANCHORS",
    COL_RACES: "EVENTS (RACES)",
    COL_FACTS: "FACTS (RESULTS / QU / PIT)",
    COL_DRIVERS: "DRIVERS",
}

ANCHOR_LABELS = {"Circuit", "Season", "Constructor", "Status"}
EVENT_LABELS = {"Race"}
FACT_LABELS = {"Result", "Qualifying", "PitStop"}
DRIVER_LABELS = {"Driver"}

MAX_VISUAL_FACT_NODES = 8

# Box styles for ax.text(..., bbox=...) on #F7F7F5 paper canvas
# label -> (facecolor, edgecolor, textcolor, linewidth, fontweight)
NODE_BOX_STYLES: Dict[str, Tuple[str, str, str, float, str]] = {
    "Driver": ("#181818", "#181818", "#F7F7F5", 2.0, "bold"),
    "Race": ("#E6E6E2", "#181818", "#181818", 2.0, "normal"),
    "Result": ("#FFFFFF", "#181818", "#181818", 2.0, "normal"),
    "Qualifying": ("#FFFFFF", "#181818", "#181818", 2.0, "normal"),
    "PitStop": ("#FFFFFF", "#181818", "#181818", 2.0, "normal"),
    "Circuit": ("#F7F7F5", "#5E7291", "#181818", 2.0, "normal"),
    "Season": ("#F7F7F5", "#5E7291", "#181818", 2.0, "normal"),
    "Constructor": ("#F7F7F5", "#5E7291", "#181818", 2.0, "normal"),
    "Status": ("#F7F7F5", "#5E7291", "#181818", 2.0, "normal"),
}

LABEL_COLORS = {k: v[0] for k, v in NODE_BOX_STYLES.items()}

_KEY_PROPS_BY_LABEL = {
    "Driver": ("code", "nationality", "dob", "driverId"),
    "Constructor": ("constructor_name", "constructor_nat", "constructorId"),
    "Circuit": ("circuit_loc", "circuit_country", "alt", "circuitId"),
    "Race": ("year", "round", "date", "name"),
    "Season": ("year",),
    "Status": ("status", "statusId"),
    "Result": ("grid", "positionOrder", "points", "laps"),
    "Qualifying": ("position", "q1", "q2", "q3"),
    "PitStop": ("stop", "lap", "duration", "milliseconds"),
}


def _node_column(label: str) -> int:
    if label in DRIVER_LABELS:
        return COL_DRIVERS
    if label in FACT_LABELS:
        return COL_FACTS
    if label in EVENT_LABELS:
        return COL_RACES
    return COL_ANCHORS


def _abbreviate_box_name(label: str, raw_name: str) -> str:
    """Abbreviate verbose F1 names so schematic node cards stay compact and crisp."""
    name = raw_name.strip()
    name = re.sub(r"\bGrand Prix\b", "GP", name, flags=re.I)
    name = re.sub(r"\bInternational Circuit\b", "Int'l", name, flags=re.I)
    name = re.sub(r"\bGrand Prix Circuit\b", "", name, flags=re.I)
    name = re.sub(r"\bStreet Circuit\b", "Street", name, flags=re.I)
    name = re.sub(r"\bCircuit\b", "", name, flags=re.I)
    name = re.sub(r"\bAutodromo Nazionale di\b", "", name, flags=re.I)
    name = re.sub(r"\s{2,}", " ", name).strip(" -")
    if len(name) > 22:
        name = name[:21].rstrip() + "…"
    return f"{label.upper()}\n{name}"


def _race_sort_key(node: Dict[str, Any]) -> Tuple[int, str]:
    props = node.get("properties") or {}
    year_val = props.get("year")
    if year_val is not None:
        try:
            return (int(year_val), str(node.get("name", "")))
        except (TypeError, ValueError):
            pass
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(node.get("name", "")))
    yr = int(m.group(1)) if m else 9999
    return (yr, str(node.get("name", "")))


def _summarize_node_properties(node: dict) -> str:
    """Format up to 4 informative node properties for the Node Table."""
    props = node.get("properties") or {}
    if not isinstance(props, dict) or not props:
        return "—"
    label = node.get("label", "")
    preferred = _KEY_PROPS_BY_LABEL.get(label, ())
    ordered_keys = [k for k in preferred if k in props and props[k] not in ("", "None")]
    if not ordered_keys:
        ordered_keys = [k for k, v in props.items() if v not in ("", "None")][:4]
    return ", ".join(f"{k}={props[k]}" for k in ordered_keys[:4]) or "—"


def _select_visual_subset(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    max_facts: int = MAX_VISUAL_FACT_NODES,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """
    Cap visual rendering to at most `max_facts` fact nodes (plus all connected
    anchor, race, and driver nodes) so schematic connectors never crowd.
    Returns (vis_nodes, vis_edges, total_fact_count, shown_fact_count).
    """
    nodes_by_id = {n["id"]: n for n in nodes}
    fact_nodes = [n for n in nodes if n.get("label") in FACT_LABELS]
    total_facts = len(fact_nodes)

    if total_facts <= max_facts:
        return list(nodes), list(edges), total_facts, total_facts

    # Map each fact node to its connected race so we select a clean chronological slice
    fact_to_race: Dict[str, Dict[str, Any]] = {}
    for e in edges:
        s, t = e["source_id"], e["target_id"]
        if s in nodes_by_id and t in nodes_by_id:
            if nodes_by_id[s]["label"] in FACT_LABELS and nodes_by_id[t]["label"] == "Race":
                fact_to_race[s] = nodes_by_id[t]
            elif nodes_by_id[t]["label"] in FACT_LABELS and nodes_by_id[s]["label"] == "Race":
                fact_to_race[t] = nodes_by_id[s]

    fact_nodes_sorted = sorted(
        fact_nodes,
        key=lambda fn: (_race_sort_key(fact_to_race[fn["id"]]) if fn["id"] in fact_to_race else (9999, fn["name"]), fn["name"]),
    )
    kept_fact_ids = {n["id"] for n in fact_nodes_sorted[:max_facts]}

    # Build adjacency to retain all directly connected Race/Driver/Anchor nodes (and Race -> Anchor)
    kept_ids = set(kept_fact_ids)
    for e in edges:
        s, t = e["source_id"], e["target_id"]
        if s in kept_fact_ids and t in nodes_by_id:
            kept_ids.add(t)
        elif t in kept_fact_ids and s in nodes_by_id:
            kept_ids.add(s)

    # Also keep anchors connected to kept Race nodes (e.g., Race -[:AT_CIRCUIT]-> Circuit, -[:IN_SEASON]-> Season)
    race_ids = {nid for nid in kept_ids if nid in nodes_by_id and nodes_by_id[nid]["label"] == "Race"}
    for e in edges:
        s, t = e["source_id"], e["target_id"]
        if s in race_ids and t in nodes_by_id and nodes_by_id[t]["label"] in ANCHOR_LABELS:
            kept_ids.add(t)
        elif t in race_ids and s in nodes_by_id and nodes_by_id[s]["label"] in ANCHOR_LABELS:
            kept_ids.add(s)

    vis_nodes = [n for n in nodes if n["id"] in kept_ids]
    vis_edges = [e for e in edges if e["source_id"] in kept_ids and e["target_id"] in kept_ids]
    return vis_nodes, vis_edges, total_facts, len(kept_fact_ids)


def build_subgraph_figure(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    max_facts: int = MAX_VISUAL_FACT_NODES,
) -> Tuple[Any, int, int]:
    """
    Build a deterministic 4-column Swiss-technical schematic Matplotlib figure
    with zero-overlap auto-sized node boxes and clean edges.
    Returns (fig, total_fact_count, shown_fact_count).
    """
    vis_nodes, vis_edges, total_facts, shown_facts = _select_visual_subset(nodes, edges, max_facts=max_facts)
    nodes_by_id = {n["id"]: n for n in vis_nodes}

    # Group nodes into the 4 fixed schematic columns
    col_buckets: Dict[int, List[Dict[str, Any]]] = {
        COL_ANCHORS: [],
        COL_RACES: [],
        COL_FACTS: [],
        COL_DRIVERS: [],
    }
    for n in vis_nodes:
        col_buckets[_node_column(n.get("label", ""))].append(n)

    # Deterministic sorting per column
    col_buckets[COL_ANCHORS].sort(key=lambda n: (n.get("label", ""), str(n.get("name", ""))))
    col_buckets[COL_RACES].sort(key=_race_sort_key)
    col_buckets[COL_DRIVERS].sort(key=lambda n: str(n.get("name", "")))

    # Align Fact nodes vertically with their connected Race node order
    race_rank = {n["id"]: idx for idx, n in enumerate(col_buckets[COL_RACES])}
    fact_to_race_rank: Dict[str, int] = {}
    for e in vis_edges:
        s, t = e["source_id"], e["target_id"]
        if s in nodes_by_id and t in nodes_by_id:
            if nodes_by_id[s]["label"] in FACT_LABELS and t in race_rank:
                fact_to_race_rank[s] = race_rank[t]
            elif nodes_by_id[t]["label"] in FACT_LABELS and s in race_rank:
                fact_to_race_rank[t] = race_rank[s]
    col_buckets[COL_FACTS].sort(key=lambda n: (fact_to_race_rank.get(n["id"], 9999), str(n.get("name", ""))))

    # Dynamic height so no two boxes ever touch or overlap
    max_in_col = max((len(v) for v in col_buckets.values()), default=1)
    fig_h = max(4.5, 0.72 * max_in_col)
    fig_w = 11.4

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)
    fig.patch.set_facecolor("#F7F7F5")
    ax.set_facecolor("#F7F7F5")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # Compute exact (x, y) coordinates evenly spaced from y=0.88 down to y=0.12
    pos: Dict[str, Tuple[float, float]] = {}
    y_top, y_bot = 0.88, 0.12
    for col_idx, bucket in col_buckets.items():
        x = COLUMN_X[col_idx]
        count = len(bucket)
        if count == 0:
            continue
        if count == 1:
            ys = [0.50]
        else:
            step = (y_top - y_bot) / (count - 1)
            ys = [y_top - i * step for i in range(count)]
        for node, y in zip(bucket, ys):
            pos[node["id"]] = (x, y)

    # Subtle column headers & 1px header hairline on #F7F7F5 canvas
    for col_idx, x in COLUMN_X.items():
        if col_buckets[col_idx]:
            ax.text(
                x,
                0.975,
                COLUMN_HEADERS[col_idx],
                ha="center",
                va="center",
                fontsize=7.6,
                fontfamily="monospace",
                color="#5C5C5C",
                zorder=2,
            )
    ax.plot([0.00, 1.00], [0.945, 0.945], color="#D6D6D0", linewidth=0.9, zorder=1)

    # Draw crisp edges behind boxes (zorder=1)
    target_counts = Counter(e["target_id"] for e in vis_edges)
    target_seen: Dict[str, int] = defaultdict(int)
    present_rels: set[str] = set()
    show_inline_labels = len(vis_edges) <= 10

    for e in vis_edges:
        sid, tid = e["source_id"], e["target_id"]
        if sid not in pos or tid not in pos:
            continue
        rel = str(e["relationship"])
        present_rels.add(rel)

        p1 = pos[sid]
        p2 = pos[tid]
        idx_t = target_seen[tid]
        target_seen[tid] += 1

        if target_counts[tid] > 1:
            # Slight curvature fanning cleanly when multiple edges converge on a target
            sign = 1.0 if (idx_t % 2 == 0) else -1.0
            rad = sign * 0.06
        else:
            rad = 0.0

        arrow = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.1,
            color="#181818",
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=26,
            shrinkB=34,
            zorder=1,
        )
        ax.add_patch(arrow)

        if show_inline_labels:
            mx = (p1[0] + p2[0]) / 2.0
            my = (p1[1] + p2[1]) / 2.0 + (0.018 if rad >= 0 else -0.018)
            ax.text(
                mx,
                my,
                rel,
                ha="center",
                va="center",
                fontsize=6.6,
                fontfamily="monospace",
                color="#5C5C5C",
                bbox={"boxstyle": "square,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#D6D6D0", "linewidth": 0.6},
                zorder=2,
            )

    # Render auto-sized rectangular node boxes on top (zorder=3)
    present_labels: set[str] = set()
    for n in vis_nodes:
        nid = n["id"]
        if nid not in pos:
            continue
        lbl = n.get("label", "Node")
        present_labels.add(lbl)
        fc, ec, tc, lw, fw = NODE_BOX_STYLES.get(lbl, ("#FFFFFF", "#181818", "#181818", 2.0, "medium"))
        box_text = _abbreviate_box_name(lbl, str(n.get("name", "")))
        x, y = pos[nid]
        ax.text(
            x,
            y,
            box_text,
            ha="center",
            va="center",
            fontsize=7.3,
            fontfamily="monospace",
            fontweight=fw,
            color=tc,
            bbox={
                "boxstyle": "square,pad=0.45",
                "facecolor": fc,
                "edgecolor": ec,
                "linewidth": lw,
            },
            zorder=3,
        )

    # Bottom editorial footer: node legend + edge-type key (when > 10 edges) + subset note
    legend_handles = [
        mpatches.Patch(
            facecolor=NODE_BOX_STYLES.get(lbl, ("#FFFFFF", "#181818", "#181818", 1.5, "medium"))[0],
            edgecolor=NODE_BOX_STYLES.get(lbl, ("#FFFFFF", "#181818", "#181818", 1.5, "medium"))[1],
            linewidth=1.2,
            label=lbl,
        )
        for lbl in sorted(present_labels)
    ]
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(0.0, -0.02),
            ncol=min(len(legend_handles), 6),
            frameon=False,
            prop={"family": "monospace", "size": 7.5},
        )

    footer_parts: List[str] = []
    if not show_inline_labels and present_rels:
        footer_parts.append("EDGES: " + " · ".join(sorted(present_rels)))
    if total_facts > shown_facts:
        footer_parts.append(f"SHOWING {shown_facts}/{total_facts} FACT NODES (FULL LIST IN TABLES BELOW)")
    if footer_parts:
        ax.text(
            1.00,
            0.005,
            "   |   ".join(footer_parts),
            ha="right",
            va="bottom",
            fontsize=7.0,
            fontfamily="monospace",
            color="#5C5C5C",
            zorder=2,
        )

    plt.tight_layout()
    return fig, total_facts, shown_facts


def render_pipeline_stepper(
    intent: str,
    entities: dict,
    trace: RetrievalResult,
    model_a_id: Optional[str] = None,
    model_b_id: Optional[str] = None,
    llm_skipped: bool = False,
) -> None:
    """Render a clean editorial hairline horizontal pipeline stepper for an in-domain turn."""
    entity_count = len([k for k, v in entities.items() if v is not None])
    row_count = len(trace.rows)
    short_a = (model_a_id or "Model A").split("/")[-1]
    short_b = (model_b_id or "Model B").split("/")[-1]
    llm_label = "SKIPPED (0 ROWS)" if llm_skipped else f"{short_a} vs {short_b}"

    stages = [
        ("1A · INTENT", intent, True),
        ("1B · ENTITIES", f"{entity_count} slot{'s' if entity_count != 1 else ''}", entity_count > 0),
        ("2 · CYPHER", f"{trace.template_name} ({row_count} rows)", True),
        ("3 · LLM", llm_label, not llm_skipped),
    ]

    cells: List[str] = []
    for idx, (tag, detail, active) in enumerate(stages):
        border_right = "border-right:1px solid #D6D6D0;" if idx < len(stages) - 1 else ""
        dot_color = "#181818" if active else "#D6D6D0"
        detail_color = "#181818" if active else "#5C5C5C"
        top_rule = "border-top:1px solid #181818;" if active else "border-top:1px solid #D6D6D0;"
        cells.append(
            f"<div style='flex:1; min-width:140px; padding:8px 12px; {top_rule} {border_right} "
            f"font-family:\"IBM Plex Mono\",monospace;'>"
            f"<div style='font-size:10px; letter-spacing:0.08em; color:#5C5C5C; text-transform:uppercase; "
            f"display:flex; align-items:center; gap:6px;'>"
            f"<span style='display:inline-block; width:6px; height:6px; background:{dot_color};'></span>"
            f"{html.escape(tag)}</div>"
            f"<div style='font-size:12px; font-weight:500; color:{detail_color}; margin-top:4px;'>"
            f"{html.escape(str(detail))}</div>"
            f"</div>"
        )

    st.markdown(
        "<div style='display:flex; flex-wrap:wrap; border-bottom:1px solid #D6D6D0; "
        "margin:4px 0 16px 0; background:transparent;'>"
        + "".join(cells)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_mpl_figure(fig: Any, facecolor: str = "#F7F7F5", dpi: int = 160) -> None:
    """Render a Matplotlib figure cleanly via PNG bytes (avoids Streamlit 1.68 st.pyplot savefig deprecation)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=facecolor, bbox_inches="tight", dpi=dpi)
    buf.seek(0)
    st.image(buf, width="stretch")


def _format_rel_statement_for_display(stmt: str) -> str:
    """Clean redundant prefixes like '(Result: Result #169' -> '(Result #169' for readable display."""
    stmt = re.sub(r"\(Result:\s*Result\s+", "(Result ", stmt)
    stmt = re.sub(r"\(Qualifying:\s*Quali\s+", "(Qualifying ", stmt)
    stmt = re.sub(r"\(PitStop:\s*PitStop\s+", "(PitStop ", stmt)
    stmt = re.sub(r"\(Season:\s*Season\s+", "(Season ", stmt)
    return stmt


def render_retrieval_trace(
    trace: RetrievalResult,
    intent: str,
    entities: dict,
    model_a_id: Optional[str] = None,
    model_b_id: Optional[str] = None,
    llm_skipped: bool = False,
) -> None:
    """Render the complete Section 5.3 retrieval trace inside a clean hairline expander."""
    with st.expander("Retrieval trace · intent, entities, subgraph, and Cypher", expanded=True):
        render_pipeline_stepper(
            intent=intent,
            entities=entities,
            trace=trace,
            model_a_id=model_a_id,
            model_b_id=model_b_id,
            llm_skipped=llm_skipped,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"<span class='ed-label'>DETECTED INTENT</span><br>`{intent}`", unsafe_allow_html=True)
            st.markdown(f"<span class='ed-label'>TEMPLATE</span><br>`{trace.template_name}`", unsafe_allow_html=True)
        with c2:
            st.markdown("<span class='ed-label'>EXTRACTED ENTITIES</span>", unsafe_allow_html=True)
            st.json(entities)

        st.markdown("<span class='ed-label'>PARAMETERISED CYPHER QUERY</span>", unsafe_allow_html=True)
        st.code(trace.cypher, language="cypher")
        st.markdown("<span class='ed-label'>QUERY PARAMETERS</span>", unsafe_allow_html=True)
        st.json(trace.params)

        st.markdown("<span class='ed-label'>RAW RETRIEVED RESULTS</span>", unsafe_allow_html=True)
        if trace.rows:
            st.dataframe(pd.DataFrame(trace.rows), width="stretch")
        else:
            st.info("Query returned 0 rows (empty result).")

        # Graphical subgraph view ONLY when nodes & edges were retrieved
        if trace.is_graphical and trace.nodes and trace.edges:
            st.markdown("<div class='ed-hairline'></div>", unsafe_allow_html=True)
            st.markdown("<span class='ed-label'>RETRIEVED KNOWLEDGE SUBGRAPH (4-COLUMN SCHEMATIC)</span>", unsafe_allow_html=True)

            fig, _, _ = build_subgraph_figure(trace.nodes, trace.edges)
            render_mpl_figure(fig, facecolor="#F7F7F5", dpi=160)
            plt.close(fig)

            # Full Node Table (with key properties) & Edge Table (never capped)
            ntab, etab = st.columns(2)
            with ntab:
                st.markdown("<span class='ed-label'>NODE TABLE (ALL RETRIEVED NODES)</span>", unsafe_allow_html=True)
                node_df = pd.DataFrame(
                    [
                        {
                            "Label": n["label"],
                            "Entity": n["name"],
                            "Key Properties": _summarize_node_properties(n),
                        }
                        for n in trace.nodes
                    ]
                )
                st.dataframe(node_df, width="stretch", hide_index=True)
            with etab:
                st.markdown("<span class='ed-label'>EDGE TABLE (ALL RETRIEVED EDGES)</span>", unsafe_allow_html=True)
                edge_df = pd.DataFrame(
                    [{"Source": e["source"], "Relationship": e["relationship"], "Target": e["target"]} for e in trace.edges]
                )
                st.dataframe(edge_df, width="stretch", hide_index=True)

            # Relationship Statements (never capped; clean scrollable monospace block, no noisy syntax highlight)
            st.markdown("<span class='ed-label'>RELATIONSHIP STATEMENTS</span>", unsafe_allow_html=True)
            clean_stmts = [_format_rel_statement_for_display(s) for s in trace.relationship_statements]
            rel_rows_html = "".join(
                f"<div style='padding:3px 0; border-bottom:1px solid #EFEFED;'>{html.escape(s)}</div>"
                for s in clean_stmts
            )
            st.markdown(
                "<div style='max-height:240px; overflow-y:auto; padding:10px 14px; "
                "border:1px solid #D6D6D0; background:#FFFFFF; "
                "font-family:\"IBM Plex Mono\",Consolas,monospace; font-size:12px; "
                "line-height:1.5; color:#181818; margin-bottom:10px;'>"
                + rel_rows_html
                + "</div>",
                unsafe_allow_html=True,
            )

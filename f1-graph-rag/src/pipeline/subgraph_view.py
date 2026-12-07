# src/pipeline/subgraph_view.py
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from src.graph.neo4j_client import RetrievalResult

# Monochrome Swiss-technical / vintage telemetry node styling
# (fill_color, text_color, edge_color)
LABEL_STYLES: Dict[str, tuple[str, str, str]] = {
    "Driver": ("#181818", "#FFFFFF", "#181818"),
    "Constructor": ("#5C5C5C", "#FFFFFF", "#181818"),
    "Circuit": ("#FFFFFF", "#181818", "#181818"),
    "Race": ("#E6E6E2", "#181818", "#181818"),
    "Season": ("#FFFFFF", "#181818", "#5C5C5C"),
    "Status": ("#B04A3A", "#FFFFFF", "#181818"),
    "Result": ("#F7F7F5", "#181818", "#181818"),
    "Qualifying": ("#5E7291", "#FFFFFF", "#181818"),
    "PitStop": ("#D8D8D2", "#181818", "#181818"),
}

LABEL_COLORS = {k: v[0] for k, v in LABEL_STYLES.items()}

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


def render_pipeline_stepper(
    intent: str,
    entities: dict,
    trace: RetrievalResult,
    model_a_id: Optional[str] = None,
    model_b_id: Optional[str] = None,
    llm_skipped: bool = False,
) -> None:
    """Render a monochrome schematic horizontal block diagram for an in-domain turn."""
    entity_count = len([k for k, v in entities.items() if v is not None])
    row_count = len(trace.rows)
    short_a = (model_a_id or "Model A").split("/")[-1]
    short_b = (model_b_id or "Model B").split("/")[-1]
    llm_label = "SKIPPED (0 ROWS)" if llm_skipped else f"{short_a} vs {short_b}"

    stages = [
        ("1a INTENT", intent, True),
        ("1b ENTITIES", f"{entity_count} slot{'s' if entity_count != 1 else ''}", entity_count > 0),
        ("2 CYPHER", f"{trace.template_name} ({row_count} rows)", True),
        ("3 LLM", llm_label, not llm_skipped),
    ]

    blocks_html: List[str] = []
    for idx, (tag, detail, active) in enumerate(stages):
        bg = "#181818" if active else "#E6E6E2"
        fg = "#FFFFFF" if active else "#5C5C5C"
        border = "2px solid #181818" if active else "1.5px dashed #5C5C5C"
        blocks_html.append(
            f"<div style='background:{bg}; color:{fg}; border:{border}; padding:6px 10px; "
            f"font-family:\"IBM Plex Mono\",monospace; font-size:0.74rem; line-height:1.35; "
            f"min-width:140px; flex:1;'>"
            f"<div style='font-weight:700; letter-spacing:0.04em; opacity:0.85;'>{html.escape(tag)}</div>"
            f"<div style='font-weight:600; margin-top:2px;'>{html.escape(str(detail))}</div>"
            f"</div>"
        )
        if idx < len(stages) - 1:
            blocks_html.append(
                "<div style='display:flex; align-items:center; padding:0 4px; "
                "font-family:\"IBM Plex Mono\",monospace; font-weight:700; color:#181818;'>→</div>"
            )

    st.markdown(
        "<div style='display:flex; flex-wrap:wrap; align-items:stretch; gap:4px; "
        "margin:4px 0 12px 0; padding:8px; background:#F7F7F5; border:2px solid #181818;'>"
        + "".join(blocks_html)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_retrieval_trace(
    trace: RetrievalResult,
    intent: str,
    entities: dict,
    model_a_id: Optional[str] = None,
    model_b_id: Optional[str] = None,
    llm_skipped: bool = False,
) -> None:
    """Render the complete Section 5.3 retrieval trace inside an expander."""
    with st.expander("RETRIEVAL TRACE // INTENT · ENTITIES · SUBGRAPH · CYPHER", expanded=True):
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
            st.markdown(f"**Detected Intent:** `{intent}`")
            st.markdown(f"**Template:** `{trace.template_name}`")
        with c2:
            st.markdown("**Extracted Entities:**")
            st.json(entities)

        st.markdown("**Parameterised Cypher Query:**")
        st.code(trace.cypher, language="cypher")
        st.markdown("**Query Parameters:**")
        st.json(trace.params)

        st.markdown("**Raw Retrieved Results:**")
        if trace.rows:
            st.dataframe(pd.DataFrame(trace.rows), use_container_width=True)
        else:
            st.info("Query returned 0 rows (empty result).")

        # Graphical subgraph view ONLY when nodes & edges were retrieved
        if trace.is_graphical and trace.nodes and trace.edges:
            st.markdown("---")
            st.markdown("#### RETRIEVED KNOWLEDGE SUBGRAPH (SCHEMATIC)")

            # 1. Monochrome Schematic Subgraph Drawing
            G = nx.DiGraph()
            present_labels: set[str] = set()
            for n in trace.nodes:
                lbl = n["label"]
                present_labels.add(lbl)
                G.add_node(n["id"], label=lbl, name=n["name"])
            for e in trace.edges:
                G.add_edge(e["source_id"], e["target_id"], rel=e["relationship"])

            fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=120)
            fig.patch.set_facecolor("#F7F7F5")
            ax.set_facecolor("#F7F7F5")

            pos = nx.spring_layout(G, seed=42, k=1.4, iterations=60)
            node_fills = [LABEL_STYLES.get(G.nodes[nid]["label"], ("#FFFFFF", "#181818", "#181818"))[0] for nid in G.nodes]
            node_edges = [LABEL_STYLES.get(G.nodes[nid]["label"], ("#FFFFFF", "#181818", "#181818"))[2] for nid in G.nodes]

            nx.draw_networkx_nodes(
                G,
                pos,
                node_color=node_fills,
                edgecolors=node_edges,
                linewidths=2.0,
                node_shape="s",
                node_size=1450,
                alpha=1.0,
                ax=ax,
            )
            nx.draw_networkx_edges(
                G,
                pos,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=15,
                width=1.6,
                edge_color="#181818",
                ax=ax,
            )

            # Draw per-node text so dark nodes get crisp white monospace text
            for nid, (nx_x, nx_y) in pos.items():
                lbl = G.nodes[nid]["label"]
                text_color = LABEL_STYLES.get(lbl, ("#FFFFFF", "#181818", "#181818"))[1]
                node_text = f"{lbl.upper()}\n{G.nodes[nid]['name'][:18]}"
                ax.text(
                    nx_x,
                    nx_y,
                    node_text,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight="bold",
                    fontfamily="monospace",
                    color=text_color,
                    zorder=5,
                )

            edge_labels = {(u, v): d["rel"] for u, v, d in G.edges(data=True)}
            nx.draw_networkx_edge_labels(
                G,
                pos,
                edge_labels=edge_labels,
                font_size=7.0,
                font_family="monospace",
                font_color="#181818",
                bbox={"facecolor": "#F7F7F5", "edgecolor": "none", "pad": 1.0},
                ax=ax,
            )

            # Clean borderless legend by Neo4j node label
            legend_handles = [
                mpatches.Patch(
                    facecolor=LABEL_STYLES.get(lbl, ("#FFFFFF", "#181818", "#181818"))[0],
                    edgecolor="#181818",
                    linewidth=1.4,
                    label=lbl,
                )
                for lbl in sorted(present_labels)
            ]
            if legend_handles:
                leg = ax.legend(
                    handles=legend_handles,
                    title="NODE LABELS",
                    loc="upper left",
                    bbox_to_anchor=(1.01, 1.0),
                    frameon=False,
                    prop={"family": "monospace", "size": 8},
                )
                leg.get_title().set_fontfamily("monospace")
                leg.get_title().set_fontsize(8)
                leg.get_title().set_fontweight("bold")

            ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # 2. Node Table (with key properties) & Edge Table
            ntab, etab = st.columns(2)
            with ntab:
                st.markdown("**Node Table**")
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
                st.dataframe(node_df, use_container_width=True, hide_index=True)
            with etab:
                st.markdown("**Edge Table**")
                edge_df = pd.DataFrame(
                    [{"Source": e["source"], "Relationship": e["relationship"], "Target": e["target"]} for e in trace.edges]
                )
                st.dataframe(edge_df, use_container_width=True, hide_index=True)

            # 3. Relationship Statements
            st.markdown("**Relationship Statements**")
            st.code("\n".join(trace.relationship_statements), language="cypher")

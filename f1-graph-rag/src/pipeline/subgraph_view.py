# src/pipeline/subgraph_view.py
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from src.graph.neo4j_client import RetrievalResult

LABEL_COLORS = {
    "Driver": "#1f6f8b",
    "Constructor": "#e08a3c",
    "Circuit": "#2a9d8f",
    "Race": "#457b9d",
    "Season": "#6d597a",
    "Status": "#d62828",
    "Result": "#8d99ae",
    "Qualifying": "#9b5de5",
    "PitStop": "#f4a261",
}


def render_retrieval_trace(trace: RetrievalResult, intent: str, entities: dict) -> None:
    """Render the complete Section 5.3 retrieval trace inside an expander."""
    with st.expander("🔍 Retrieval Trace (Intent, Entities, Subgraph & Cypher)", expanded=True):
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
            st.markdown("#### Retrieved Knowledge Subgraph")

            # 1. Subgraph Drawing
            G = nx.DiGraph()
            for n in trace.nodes:
                G.add_node(n["id"], label=n["label"], name=n["name"])
            for e in trace.edges:
                G.add_edge(e["source_id"], e["target_id"], rel=e["relationship"])

            fig, ax = plt.subplots(figsize=(8.5, 4.3), dpi=110)
            pos = nx.spring_layout(G, seed=42, k=1.1)
            node_colors = [LABEL_COLORS.get(G.nodes[nid]["label"], "#777777") for nid in G.nodes]
            node_labels = {nid: f"{G.nodes[nid]['label']}\n{G.nodes[nid]['name'][:22]}" for nid in G.nodes}

            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=950, alpha=0.92, ax=ax)
            nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", arrowsize=14, edge_color="#555555", ax=ax)
            nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=7.5, font_weight="bold", ax=ax)
            edge_labels = {(u, v): d["rel"] for u, v, d in G.edges(data=True)}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, font_color="#222222", ax=ax)
            ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # 2. Node Table & Edge Table
            ntab, etab = st.columns(2)
            with ntab:
                st.markdown("**Node Table**")
                node_df = pd.DataFrame([{"Label": n["label"], "Entity": n["name"]} for n in trace.nodes])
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
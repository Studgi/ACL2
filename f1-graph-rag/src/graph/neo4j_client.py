# src/graph/neo4j_client.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase


@dataclass
class RetrievalResult:
    template_name: str
    cypher: str
    params: Dict[str, Any]
    rows: List[Dict[str, Any]]
    is_graphical: bool
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    relationship_statements: List[str] = field(default_factory=list)
    scope_note: str = ""


class Neo4jClient:
    """Parameterised Neo4j driver wrapper matching Milestone 2's schema."""

    def __init__(self, uri: str, username: str, password: str, database: Optional[str] = None) -> None:
        self._driver = GraphDatabase.driver(uri, auth=(username, password))
        self._database = database

    def close(self) -> None:
        self._driver.close()

    def get_schema_counts(self) -> Dict[str, Any]:
        """Read-only check of Milestone 2 node/relationship counts and labels (graceful offline fallback)."""
        try:
            with self._driver.session(database=self._database) as session:
                n_rec = session.run("MATCH (n) RETURN count(n) AS nodes").single()
                r_rec = session.run("MATCH ()-[r]->() RETURN count(r) AS rels").single()
                lbls = [rec["label"] for rec in session.run("CALL db.labels() YIELD label RETURN label")]
            return {
                "online": True,
                "nodes": int(n_rec["nodes"]) if n_rec else 0,
                "relationships": int(r_rec["rels"]) if r_rec else 0,
                "labels": sorted(lbls),
            }
        except Exception as exc:
            return {"online": False, "error": str(exc)}

    def run_template(
        self,
        template_name: str,
        cypher: str,
        params: Dict[str, Any],
        graph_cypher: Optional[str] = None,
        scope_note: str = "Ergast F1 Knowledge Graph (1950-2024).",
    ) -> RetrievalResult:
        with self._driver.session(database=self._database) as session:
            # 1. Execute deterministic parameterised query for tabular facts
            rows = [dict(rec) for rec in session.run(cypher, **params)]

            # 2. If the query is graphical and returned data, fetch the small subgraph for UI display
            nodes_map: Dict[str, Dict[str, Any]] = {}
            edges_list: List[Dict[str, Any]] = []
            rel_statements: List[str] = []

            if graph_cypher and rows:
                seen_edges = set()
                for rec in session.run(graph_cypher, **params):
                    for val in rec.values():
                        self._collect_graph_objects(val, nodes_map, edges_list, seen_edges, rel_statements)

        return RetrievalResult(
            template_name=template_name,
            cypher=cypher.strip(),
            params=params,
            rows=rows,
            is_graphical=bool(nodes_map and edges_list),
            nodes=list(nodes_map.values()),
            edges=edges_list,
            relationship_statements=sorted(set(rel_statements)),
            scope_note=scope_note,
        )

    @staticmethod
    def _node_display_label(node) -> str:
        props = dict(node)
        labels = list(node.labels)
        lbl = labels[0] if labels else "Node"
        if lbl == "Driver":
            return f"{props.get('forename', '')} {props.get('surname', '')}".strip()
        if lbl == "Constructor":
            return str(props.get("constructor_name", props.get("constructorId")))
        if lbl == "Circuit":
            return str(props.get("circuit_name", props.get("circuitId")))
        if lbl == "Race":
            return f"{props.get('year', '')} {props.get('name', '')}".strip()
        if lbl == "Season":
            return f"Season {props.get('year')}"
        if lbl == "Status":
            return str(props.get("status"))
        if lbl == "Result":
            return f"Result #{props.get('resultId')} (P{props.get('positionOrder')})"
        if lbl == "Qualifying":
            return f"Quali #{props.get('qualifyId')} (P{props.get('position')})"
        if lbl == "PitStop":
            return f"PitStop #{props.get('stop')} ({props.get('duration')}s)"
        return str(props)

    def _collect_graph_objects(self, obj, nodes_map, edges_list, seen_edges, rel_statements) -> None:
        from neo4j.graph import Node, Path, Relationship

        if isinstance(obj, Node):
            nid = obj.element_id
            if nid not in nodes_map:
                lbl = next(iter(obj.labels), "Node")
                nodes_map[nid] = {
                    "id": nid,
                    "label": lbl,
                    "name": self._node_display_label(obj),
                    "properties": {k: str(v) for k, v in dict(obj).items()},
                }
        elif isinstance(obj, Relationship):
            self._collect_graph_objects(obj.start_node, nodes_map, edges_list, seen_edges, rel_statements)
            self._collect_graph_objects(obj.end_node, nodes_map, edges_list, seen_edges, rel_statements)
            eid = obj.element_id
            if eid not in seen_edges:
                seen_edges.add(eid)
                s = nodes_map[obj.start_node.element_id]
                e = nodes_map[obj.end_node.element_id]
                edges_list.append({
                    "source": s["name"],
                    "source_id": s["id"],
                    "relationship": obj.type,
                    "target": e["name"],
                    "target_id": e["id"],
                })
                rel_statements.append(
                    f"({s['label']}: {s['name']})-[:{obj.type}]->({e['label']}: {e['name']})"
                )
        elif isinstance(obj, Path):
            for n in obj.nodes:
                self._collect_graph_objects(n, nodes_map, edges_list, seen_edges, rel_statements)
            for r in obj.relationships:
                self._collect_graph_objects(r, nodes_map, edges_list, seen_edges, rel_statements)
        elif isinstance(obj, list):
            for item in obj:
                self._collect_graph_objects(item, nodes_map, edges_list, seen_edges, rel_statements)
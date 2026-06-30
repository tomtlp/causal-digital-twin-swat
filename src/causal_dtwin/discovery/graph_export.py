"""学习因果图的导出工具。"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import yaml


def edges_to_digraph(nodes: list[str], edges: pd.DataFrame) -> nx.DiGraph:
    """根据边表构造有向图。"""
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for row in edges.itertuples(index=False):
        graph.add_edge(
            str(row.source),
            str(row.target),
            lag=int(getattr(row, "lag", 1)),
            score=float(getattr(row, "score", 1.0)),
        )
    return graph


def export_graph_yaml(graph: nx.DiGraph, output_path: str | Path) -> None:
    """导出与现有流程兼容的 YAML 图配置。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "nodes": list(graph.nodes),
        "edges": [
            {
                "source": source,
                "target": target,
                "lag": int(attrs.get("lag", 1)),
                "score": float(attrs.get("score", 1.0)),
            }
            for source, target, attrs in graph.edges(data=True)
        ],
    }
    output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

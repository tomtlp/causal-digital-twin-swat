"""因果图加载和构造工具。"""

from pathlib import Path

import networkx as nx
import yaml


def load_graph_config(path: str | Path) -> dict:
    """读取 YAML 图配置。"""
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_digraph(config: dict) -> nx.DiGraph:
    """根据配置字典构造有向图。"""
    graph = nx.DiGraph()
    graph.add_nodes_from(config.get("nodes", []))
    for edge in config.get("edges", []):
        graph.add_edge(edge["source"], edge["target"])
    return graph

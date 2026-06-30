"""因果图可视化辅助函数。"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx


def save_graph_plot(graph: nx.DiGraph, output_path: str | Path) -> None:
    """保存一张简单的因果图。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    pos = nx.spring_layout(graph, seed=42)
    nx.draw_networkx(graph, pos=pos, with_labels=True, node_color="#dbeafe")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

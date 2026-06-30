"""把学习得到的因果图和参考图做结构比较。"""

from __future__ import annotations

import networkx as nx


def edge_set(graph: nx.DiGraph) -> set[tuple[str, str]]:
    """把有向边统一转换成字符串元组集合。"""
    return {(str(source), str(target)) for source, target in graph.edges}


def compare_graphs(reference: nx.DiGraph, candidate: nx.DiGraph) -> dict[str, object]:
    """计算边级 precision / recall / F1 和结构汉明距离。"""
    ref_edges = edge_set(reference)
    cand_edges = edge_set(candidate)
    true_positive = ref_edges & cand_edges
    false_positive = cand_edges - ref_edges
    false_negative = ref_edges - cand_edges
    reversed_edges = {
        edge for edge in false_positive if (edge[1], edge[0]) in false_negative
    }
    precision = len(true_positive) / len(cand_edges) if cand_edges else 0.0
    recall = len(true_positive) / len(ref_edges) if ref_edges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    shd = len(false_positive) + len(false_negative) - len(reversed_edges)
    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "structural_hamming_distance": float(shd),
        "reference_edges": len(ref_edges),
        "candidate_edges": len(cand_edges),
        "matched_edges": sorted(true_positive),
        "missing_edges": sorted(false_negative),
        "extra_edges": sorted(false_positive),
        "reversed_edges": sorted(reversed_edges),
    }

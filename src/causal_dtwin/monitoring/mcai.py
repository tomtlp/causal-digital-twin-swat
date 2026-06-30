"""机制级因果异常指数 MCAI。"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from causal_dtwin.detection.threshold import estimate_threshold
from causal_dtwin.monitoring.causal_scores import aggregate_mechanism_scores


def compute_mcai(
    residual_table: pd.DataFrame,
    aggregate: str = "max",
    graph: nx.DiGraph | None = None,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """由归一化机制残差聚合得到 MCAI(t)。

    `aggregate="topology"` 对应论文 Eq.(20)：
    MCAI(t) = sum_i alpha_i * Score_causal(V_i, t)，其中 alpha_i 由图中
    ancestors / descendants 数量决定。
    """
    if residual_table.empty:
        return pd.Series(dtype=float, name="mcai")
    if aggregate in {"topology", "weighted_sum"}:
        weight_map = weights or topology_weights(graph, list(residual_table.columns))
        aligned = pd.Series(weight_map).reindex(residual_table.columns).fillna(0.0)
        if float(aligned.sum()) <= 0:
            aligned = pd.Series(1.0 / len(residual_table.columns), index=residual_table.columns)
        return residual_table.mul(aligned, axis=1).sum(axis=1).rename("mcai")
    return aggregate_mechanism_scores(residual_table, method=aggregate)


def topology_weights(graph: nx.DiGraph | None, nodes: list[str]) -> dict[str, float]:
    """按论文 Eq.(20) 计算图拓扑权重 alpha_i。

    alpha_i = (|Descendants(V_i)| + |Ancestors(V_i)|) / (2n)。
    对当前残差列归一化一次，避免只有少量机制列时 MCAI 量纲过小。
    """
    if not nodes:
        return {}
    if graph is None:
        return {node: 1.0 / len(nodes) for node in nodes}

    n = max(len(graph.nodes), 1)
    raw = {}
    for node in nodes:
        if node not in graph:
            raw[node] = 0.0
            continue
        raw[node] = (len(nx.descendants(graph, node)) + len(nx.ancestors(graph, node))) / (2.0 * n)
    total = sum(raw.values())
    if total <= 0:
        return {node: 1.0 / len(nodes) for node in nodes}
    return {node: value / total for node, value in raw.items()}


def fit_mcai_threshold(
    normal_mcai: pd.Series,
    method: str = "quantile",
    quantile: float = 0.995,
) -> float:
    """用正常数据上的 MCAI(t) 拟合在线监控阈值。"""
    return estimate_threshold(normal_mcai, method=method, quantile=quantile, scale=1.0)


def rolling_mcai(score: pd.Series, window: int, mode: str = "mean") -> pd.Series:
    """为多尺度检测构造 tau 窗口内的 MCAI 序列。"""
    if window <= 1:
        return score.copy()
    if mode == "sum":
        return score.rolling(window=window, min_periods=1).sum().rename(score.name)
    return score.rolling(window=window, min_periods=1).mean().rename(score.name)

"""可选的 causal-learn PC 适配器，用于滞后展开后的数据。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.discovery.tdmi import lagged_parent_scores, select_candidate_edges


def discover_with_causallearn_pc(
    df: pd.DataFrame,
    variables: list[str],
    max_lag: int = 5,
    alpha: float = 0.05,
    min_score: float = 0.08,
    top_k_parents: int = 3,
) -> pd.DataFrame:
    """在 causal-learn 可用时使用 PC 算法发现候选边。

    静态 PC 直接用于原始时间序列时容易产生反时间方向的边，因此这里先做
    滞后展开；若依赖不可用或结果为空，则退回 TDMI 候选筛选。
    """
    try:
        from causallearn.search.ConstraintBased.PC import pc
    except Exception:
        scores = lagged_parent_scores(df, variables=variables, max_lag=max_lag)
        result = select_candidate_edges(scores, min_score=min_score, top_k_parents=top_k_parents)
        result["method"] = "tdmi_fallback"
        return result

    lagged = _lag_expanded_frame(df, variables, max_lag=max_lag)
    cg = pc(lagged.to_numpy(), alpha=alpha)
    labels = list(lagged.columns)
    edges = []
    graph = cg.G.graph
    for i, source_label in enumerate(labels):
        for j, target_label in enumerate(labels):
            if i == j or graph[i, j] == 0:
                continue
            source, source_lag = _split_lag_label(source_label)
            target, target_lag = _split_lag_label(target_label)
            if target_lag != 0 or source_lag <= 0 or source == target:
                continue
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "lag": source_lag,
                    "score": 1.0,
                    "method": "causallearn_pc",
                }
            )
    result = pd.DataFrame(edges)
    if result.empty:
        scores = lagged_parent_scores(df, variables=variables, max_lag=max_lag)
        result = select_candidate_edges(scores, min_score=min_score, top_k_parents=top_k_parents)
        result["method"] = "tdmi_fallback"
    return result


def _lag_expanded_frame(df: pd.DataFrame, variables: list[str], max_lag: int) -> pd.DataFrame:
    data = df.loc[:, variables].apply(pd.to_numeric, errors="coerce")
    columns = {}
    for variable in variables:
        columns[f"{variable}_lag0"] = data[variable]
        for lag in range(1, max_lag + 1):
            columns[f"{variable}_lag{lag}"] = data[variable].shift(lag)
    return pd.DataFrame(columns).dropna()


def _split_lag_label(label: str) -> tuple[str, int]:
    variable, lag_text = label.rsplit("_lag", 1)
    return variable, int(lag_text)

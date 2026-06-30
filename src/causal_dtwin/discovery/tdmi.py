"""基于滞后依赖的候选父节点发现。

这里实现的是一个实用 TDMI 风格 baseline：先计算每个候选父节点和目标
变量之间最强的滞后关联，再保留排名靠前的候选边。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lagged_parent_scores(
    df: pd.DataFrame,
    variables: list[str],
    max_lag: int = 5,
) -> pd.DataFrame:
    """为滞后候选父节点关系打分。"""
    rows = []
    data = df.loc[:, variables].apply(pd.to_numeric, errors="coerce").dropna()
    for target in variables:
        target_series = data[target]
        for source in variables:
            if source == target:
                continue
            for lag in range(1, max_lag + 1):
                aligned = pd.concat(
                    [data[source].shift(lag).rename("source"), target_series.rename("target")],
                    axis=1,
                ).dropna()
                if len(aligned) < 20:
                    continue
                if aligned["source"].std(ddof=0) <= 1e-12 or aligned["target"].std(ddof=0) <= 1e-12:
                    continue
                score = abs(float(aligned["source"].corr(aligned["target"])))
                if np.isnan(score):
                    score = 0.0
                rows.append({"source": source, "target": target, "lag": lag, "score": score})
    if not rows:
        return pd.DataFrame(columns=["source", "target", "lag", "score"])
    return pd.DataFrame(rows).sort_values(["target", "score"], ascending=[True, False])


def select_candidate_edges(
    scores: pd.DataFrame,
    min_score: float = 0.08,
    top_k_parents: int = 3,
) -> pd.DataFrame:
    """为每个目标变量选择最强的候选父节点。"""
    if scores.empty:
        return scores
    selected = []
    for _, group in scores.loc[scores["score"].ge(min_score)].groupby("target"):
        best_per_source = group.sort_values("score", ascending=False).drop_duplicates("source")
        selected.append(best_per_source.head(top_k_parents))
    if not selected:
        return pd.DataFrame(columns=scores.columns)
    return pd.concat(selected, ignore_index=True).sort_values("score", ascending=False)

"""根因定位评估指标。"""

from __future__ import annotations

import pandas as pd


def evaluate_root_cause_ranking(
    ranking: pd.DataFrame,
    true_root: str | list[str] | None,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """计算 Top-k accuracy 和 MRR。

    `true_root` 可以是单个变量，也可以是多个可接受根因。
    """
    if true_root is None or ranking.empty or "variable" not in ranking.columns:
        return {**{f"top_{k}": 0.0 for k in ks}, "mrr": 0.0}
    roots = {true_root} if isinstance(true_root, str) else set(true_root)
    ordered = [str(value) for value in ranking["variable"].tolist()]
    result = {f"top_{k}": float(any(variable in roots for variable in ordered[:k])) for k in ks}
    reciprocal = 0.0
    for idx, variable in enumerate(ordered, start=1):
        if variable in roots:
            reciprocal = 1.0 / idx
            break
    result["mrr"] = reciprocal
    return result


def summarize_root_cause_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """汇总多个攻击场景的根因定位指标均值。"""
    if not rows:
        return {"top_1": 0.0, "top_3": 0.0, "top_5": 0.0, "mrr": 0.0}
    frame = pd.DataFrame(rows)
    return {column: float(frame[column].mean()) for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])}

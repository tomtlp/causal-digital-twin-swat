"""因果异常分数辅助函数。"""

from __future__ import annotations

import pandas as pd


def aggregate_mechanism_scores(residual_table: pd.DataFrame, method: str = "max") -> pd.Series:
    """把多个机制残差聚合成单个 MCAI(t) 分数。"""
    if residual_table.empty:
        return pd.Series(dtype=float, name="mcai")
    if method == "mean":
        score = residual_table.mean(axis=1)
    else:
        score = residual_table.max(axis=1)
    return score.rename("mcai")

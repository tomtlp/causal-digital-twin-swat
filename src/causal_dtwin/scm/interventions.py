"""简单 do-intervention 辅助函数。"""

from __future__ import annotations

import pandas as pd


def apply_do(df: pd.DataFrame, interventions: dict[str, float]) -> pd.DataFrame:
    """返回一个已应用 do-intervention 赋值的数据副本。"""
    result = df.copy()
    for variable, value in interventions.items():
        if variable in result.columns:
            result[variable] = value
    return result

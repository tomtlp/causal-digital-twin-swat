"""时间增强工具：把多变量时间序列展开成滞后变量表。"""

from __future__ import annotations

import pandas as pd


def temporal_augmentation(
    df: pd.DataFrame,
    variables: list[str],
    max_lag: int,
    include_lag0: bool = True,
) -> pd.DataFrame:
    """构造 lagged variables 表。

    输出列名形如 ``FIT101__lag3``，表示 FIT101(t-3)。
    ``lag0`` 通常作为目标变量当前时刻，``lag1...lagK`` 作为候选父节点。
    """
    data = df.loc[:, variables].apply(pd.to_numeric, errors="coerce")
    columns: dict[str, pd.Series] = {}
    start_lag = 0 if include_lag0 else 1
    for variable in variables:
        for lag in range(start_lag, max_lag + 1):
            columns[lagged_name(variable, lag)] = data[variable].shift(lag)
    return pd.DataFrame(columns, index=df.index).dropna().reset_index(drop=True)


def lagged_name(variable: str, lag: int) -> str:
    """返回统一滞后列名。"""
    return f"{variable}__lag{lag}"


def parse_lagged_name(name: str) -> tuple[str, int]:
    """解析 ``变量__lag阶数`` 列名。"""
    variable, lag_text = name.rsplit("__lag", 1)
    return variable, int(lag_text)


"""局部 PC 条件独立检验。

流程：
1. TDMI / 滞后相关筛出每个目标的候选父节点。
2. 对每条候选边做 partial correlation 条件独立检验。
3. 若存在某个条件集让 source 与 target 条件独立，则删除该边。
4. 保留显著依赖边，得到有向的滞后因果候选图。
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import norm

from causal_dtwin.discovery.tdmi import lagged_parent_scores, select_candidate_edges
from causal_dtwin.discovery.temporal import lagged_name, temporal_augmentation


def discover_with_local_pc(
    df: pd.DataFrame,
    variables: list[str],
    max_lag: int = 5,
    alpha: float = 0.05,
    min_score: float = 0.08,
    top_k_parents: int = 3,
    max_condition_set: int = 2,
    condition_on_target_lags: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """使用 TDMI + Local PC 学习候选因果边。

    返回：
    - kept_edges: 通过条件独立检验后保留的边
    - tests: 每条候选边的检验明细，便于写报告和调参
    """
    scores = lagged_parent_scores(df, variables=variables, max_lag=max_lag)
    candidates = select_candidate_edges(scores, min_score=min_score, top_k_parents=top_k_parents)
    if candidates.empty:
        empty = pd.DataFrame(columns=["source", "target", "lag", "score", "partial_corr", "p_value", "method"])
        return empty, empty.copy()

    augmented = temporal_augmentation(df, variables=variables, max_lag=max_lag, include_lag0=True)
    kept_rows: list[dict] = []
    test_rows: list[dict] = []
    for target, group in candidates.groupby("target"):
        target_col = lagged_name(str(target), 0)
        candidate_rows = list(group.sort_values("score", ascending=False).itertuples(index=False))
        candidate_cols = [lagged_name(str(row.source), int(row.lag)) for row in candidate_rows]
        target_lag_controls = (
            [lagged_name(str(target), lag) for lag in range(1, max_lag + 1)]
            if condition_on_target_lags
            else []
        )
        target_lag_controls = [column for column in target_lag_controls if column in augmented.columns]

        for row, source_col in zip(candidate_rows, candidate_cols):
            other_candidate_cols = [column for column in candidate_cols if column != source_col and column in augmented.columns]
            decision = local_pc_edge_test(
                augmented,
                x_col=source_col,
                y_col=target_col,
                base_condition_cols=target_lag_controls,
                candidate_condition_cols=other_candidate_cols,
                alpha=alpha,
                max_condition_set=max_condition_set,
            )
            test_row = {
                "source": str(row.source),
                "target": str(row.target),
                "lag": int(row.lag),
                "score": float(row.score),
                **decision,
                "method": "local_pc",
            }
            test_rows.append(test_row)
            if not decision["removed"]:
                kept_rows.append(test_row)

    kept_edges = pd.DataFrame(kept_rows)
    tests = pd.DataFrame(test_rows)
    if kept_edges.empty:
        kept_edges = pd.DataFrame(columns=["source", "target", "lag", "score", "partial_corr", "p_value", "method"])
    return kept_edges.sort_values("score", ascending=False).reset_index(drop=True), tests


def local_pc_edge_test(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    base_condition_cols: list[str],
    candidate_condition_cols: list[str],
    alpha: float,
    max_condition_set: int,
) -> dict:
    """对单条候选边做局部 PC 删除检验。"""
    best_dependent = {"partial_corr": 0.0, "p_value": 1.0, "condition_set": "", "removed": True}
    max_size = min(max_condition_set, len(candidate_condition_cols))
    for size in range(0, max_size + 1):
        for subset in combinations(candidate_condition_cols, size):
            condition_cols = list(dict.fromkeys([*base_condition_cols, *subset]))
            result = partial_correlation_test(data, x_col, y_col, condition_cols)
            condition_set = ",".join(condition_cols)
            if abs(result["partial_corr"]) > abs(best_dependent["partial_corr"]):
                best_dependent = {
                    "partial_corr": result["partial_corr"],
                    "p_value": result["p_value"],
                    "condition_set": condition_set,
                    "removed": result["p_value"] > alpha,
                }
            # PC 逻辑：只要存在一个条件集使其独立，就删除边。
            if result["p_value"] > alpha:
                return {
                    "partial_corr": result["partial_corr"],
                    "p_value": result["p_value"],
                    "condition_set": condition_set,
                    "removed": True,
                }
    best_dependent["removed"] = False
    return best_dependent


def partial_correlation_test(data: pd.DataFrame, x_col: str, y_col: str, condition_cols: Iterable[str]) -> dict[str, float]:
    """基于线性残差的 partial correlation Fisher-z 检验。"""
    columns = [x_col, y_col, *condition_cols]
    frame = data.loc[:, columns].replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < len(columns) + 5:
        return {"partial_corr": 0.0, "p_value": 1.0}

    x = frame[x_col].to_numpy(dtype=float)
    y = frame[y_col].to_numpy(dtype=float)
    z_cols = list(condition_cols)
    if z_cols:
        z = frame.loc[:, z_cols].to_numpy(dtype=float)
        x_resid = residualize(x, z)
        y_resid = residualize(y, z)
    else:
        x_resid = x - x.mean()
        y_resid = y - y.mean()

    if np.std(x_resid) <= 1e-12 or np.std(y_resid) <= 1e-12:
        return {"partial_corr": 0.0, "p_value": 1.0}
    r = float(np.corrcoef(x_resid, y_resid)[0, 1])
    r = float(np.clip(r, -0.999999, 0.999999))
    dof = max(len(frame) - len(z_cols) - 3, 1)
    z_score = np.sqrt(dof) * np.arctanh(r)
    p_value = float(2.0 * (1.0 - norm.cdf(abs(z_score))))
    return {"partial_corr": r, "p_value": p_value}


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """把 values 对 controls 做线性回归后返回残差。"""
    design = np.column_stack([np.ones(len(controls)), controls])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coef

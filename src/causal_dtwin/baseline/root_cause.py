"""LIT101 baseline 的根因定位阶段。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.baseline.context import Lit101BaselineContext
from causal_dtwin.root_cause.causal_residual import CausalResidualRootCauseScorer


def score_lit101_root_causes(
    context: Lit101BaselineContext,
    predictions: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """对最严重异常事件窗口进行根因打分。"""
    root_cfg = context.config.get("root_cause", {})
    # 根因分数综合机制残差、数值偏移、图距离和目标变量先验。
    scorer = CausalResidualRootCauseScorer(
        graph=context.graph,
        target=context.target,
        candidates=root_cfg.get("candidates", context.variables),
        input_window=int(root_cfg.get("input_window", 5)),
        model_type=str(root_cfg.get("mechanism_model", "ridge")),
        random_state=context.random_seed,
        mechanism_score_weight=float(root_cfg.get("mechanism_score_weight", 1.5)),
        value_shift_score_weight=float(root_cfg.get("value_shift_score_weight", 0.35)),
        source_value_weight=float(root_cfg.get("source_value_weight", 0.35)),
        target_prior_weight=float(root_cfg.get("target_prior_weight", 1.25)),
    ).fit(context.normal_train)

    # 当前 baseline 先分析 max_residual 最大的事件，后续可扩展为逐事件根因报告。
    event_window = select_event_window(
        predictions,
        events,
        min_length=int(context.config.get("detection", {}).get("min_event_length", 5)),
    )
    if event_window.empty:
        return pd.DataFrame()
    row_indices = event_window["row_index"].astype(int).to_list()
    raw_event = context.attack_df.loc[context.attack_df.index.intersection(row_indices)].copy()
    if raw_event.empty:
        return pd.DataFrame()
    return scorer.score(raw_event).head(int(root_cfg.get("top_k", 5)))


def select_event_window(predictions: pd.DataFrame, events: pd.DataFrame, min_length: int) -> pd.DataFrame:
    """选择用于根因定位的异常窗口。"""
    if not events.empty:
        best = events.sort_values(["max_residual", "length"], ascending=False).iloc[0]
        return predictions.iloc[int(best["start_pos"]) : int(best["end_pos"]) + 1].copy()
    if predictions.empty:
        return predictions
    window = max(1, min(min_length, len(predictions)))
    center = int(predictions["residual"].idxmax())
    start = max(0, center - window // 2)
    end = min(len(predictions), start + window)
    return predictions.iloc[start:end].copy()

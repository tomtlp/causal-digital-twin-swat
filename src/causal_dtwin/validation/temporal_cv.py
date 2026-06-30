"""SCM 机制模型的时间序列交叉验证。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.evaluation.metrics import precision_recall_f1
from causal_dtwin.scm.metrics import evaluate_scm_mechanisms
from causal_dtwin.scm.structural_model import StructuralCausalModel


def temporal_split_indices(n_rows: int, n_splits: int = 3, min_train_size: int = 1000) -> list[tuple[slice, slice]]:
    """创建 expanding-window 时间切分，避免把未来数据泄漏到训练阶段。"""
    if n_rows <= min_train_size + n_splits:
        split_at = max(1, n_rows // 2)
        return [(slice(0, split_at), slice(split_at, n_rows))]

    fold_size = max(1, (n_rows - min_train_size) // n_splits)
    splits = []
    for fold in range(n_splits):
        train_end = min_train_size + fold * fold_size
        val_end = n_rows if fold == n_splits - 1 else min(n_rows, train_end + fold_size)
        if val_end > train_end:
            splits.append((slice(0, train_end), slice(train_end, val_end)))
    return splits


def validate_scm_temporal(
    df: pd.DataFrame,
    graph,
    input_window: int = 5,
    continuous_model: str = "random_forest",
    actuator_model: str = "logistic",
    n_splits: int = 3,
    min_train_size: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """在多个时间折上训练 SCM，并记录 train/calibration 的机制指标。"""
    rows = []
    for fold_id, (train_slice, val_slice) in enumerate(temporal_split_indices(len(df), n_splits, min_train_size), start=1):
        train_df = df.iloc[train_slice].copy()
        val_df = df.iloc[val_slice].copy()
        scm = StructuralCausalModel(
            graph=graph,
            input_window=input_window,
            continuous_model=continuous_model,
            actuator_model=actuator_model,
            random_state=random_state,
        ).fit(train_df)
        fold_metrics = evaluate_scm_mechanisms(scm, train_df=train_df, calibration_df=val_df)
        fold_metrics["fold"] = fold_id
        fold_metrics["train_rows"] = len(train_df)
        fold_metrics["validation_rows"] = len(val_df)
        rows.extend(fold_metrics.to_dict("records"))
    return pd.DataFrame(rows)


def labeled_detection_metrics(y_true: pd.Series, score: pd.Series, threshold: float) -> dict[str, float]:
    """把连续异常分数按阈值离散化后，计算 precision / recall / F1。"""
    return precision_recall_f1(y_true.astype(bool), score.gt(threshold))

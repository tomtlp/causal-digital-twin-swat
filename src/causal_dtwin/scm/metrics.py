"""SCM 机制模型评估指标。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score


def evaluate_prediction_frame(frame: pd.DataFrame, task: str, split: str) -> dict[str, float | str | int]:
    """根据预测明细表计算回归或分类指标。"""
    row: dict[str, float | str | int] = {
        "split": split,
        "n_samples": int(len(frame)),
        "mean_residual": float(frame["residual"].mean()) if not frame.empty else 0.0,
        "p95_residual": float(frame["residual"].quantile(0.95)) if not frame.empty else 0.0,
        "mean_normalized_residual": float(frame["normalized_residual"].mean()) if not frame.empty else 0.0,
        "p95_normalized_residual": float(frame["normalized_residual"].quantile(0.95)) if not frame.empty else 0.0,
    }
    if frame.empty:
        return row
    if task == "classification":
        row["accuracy"] = float(accuracy_score(frame["y_true"], frame["y_pred"]))
        row["error_rate"] = float(1.0 - row["accuracy"])
    else:
        y_true = pd.to_numeric(frame["y_true"], errors="coerce")
        y_pred = pd.to_numeric(frame["y_pred"], errors="coerce")
        valid = ~(y_true.isna() | y_pred.isna())
        y_true = y_true.loc[valid]
        y_pred = y_pred.loc[valid]
        row["mae"] = float(mean_absolute_error(y_true, y_pred))
        row["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        row["r2"] = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return row


def evaluate_scm_mechanisms(scm, train_df: pd.DataFrame, calibration_df: pd.DataFrame) -> pd.DataFrame:
    """评估 SCM 中每个机制在 train / calibration 上的表现。"""
    rows = []
    for node, mechanism in scm.mechanisms.items():
        for split, df in [("train", train_df), ("calibration", calibration_df)]:
            frame = mechanism.prediction_frame(df)
            row = evaluate_prediction_frame(frame, task=mechanism.task, split=split)
            row["node"] = node
            row["task"] = mechanism.task
            rows.append(row)
    return pd.DataFrame(rows)


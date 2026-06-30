"""干预/自然实验验证的辅助函数。"""

from __future__ import annotations

import pandas as pd


def residual_shift_test(normal_scores: pd.Series, event_scores: pd.Series) -> dict[str, float]:
    """比较正常窗口和事件窗口的异常分数漂移。"""
    return {
        "normal_mean": float(normal_scores.mean()),
        "event_mean": float(event_scores.mean()),
        "mean_shift": float(event_scores.mean() - normal_scores.mean()),
        "normal_p95": float(normal_scores.quantile(0.95)),
        "event_p95": float(event_scores.quantile(0.95)),
    }

"""残差异常检测的阈值估计方法。"""

import numpy as np
import pandas as pd


def quantile_threshold(residuals: pd.Series, quantile: float = 0.995) -> float:
    """使用残差分位数估计异常阈值。"""
    if residuals.empty:
        raise ValueError("Cannot estimate threshold from empty residuals.")
    return float(residuals.quantile(quantile))


def mad_threshold(residuals: pd.Series, scale: float = 6.0) -> float:
    """使用中位数绝对偏差估计鲁棒阈值。"""
    if residuals.empty:
        raise ValueError("Cannot estimate threshold from empty residuals.")
    median = float(residuals.median())
    mad = float(np.median(np.abs(residuals - median)))
    robust_sigma = 1.4826 * mad
    return median + scale * max(robust_sigma, 1e-9)


def std_threshold(residuals: pd.Series, scale: float = 4.0) -> float:
    """使用均值加标准差倍数估计阈值。"""
    if residuals.empty:
        raise ValueError("Cannot estimate threshold from empty residuals.")
    return float(residuals.mean() + scale * residuals.std(ddof=0))


def estimate_threshold(
    residuals: pd.Series,
    method: str = "quantile",
    quantile: float = 0.995,
    scale: float = 1.0,
) -> float:
    """根据方法名选择残差阈值估计策略。"""
    method = method.lower()
    if method == "quantile":
        return quantile_threshold(residuals, quantile=quantile) * scale
    if method == "mad":
        return mad_threshold(residuals, scale=scale)
    if method == "std":
        return std_threshold(residuals, scale=scale)
    raise ValueError(f"Unsupported threshold method: {method}")

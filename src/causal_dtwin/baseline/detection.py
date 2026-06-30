"""LIT101 baseline 的残差异常检测阶段。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from causal_dtwin.baseline.context import DetectionResult, Lit101BaselineContext
from causal_dtwin.detection.detector import ResidualThresholdDetector
from causal_dtwin.detection.events import events_to_frame
from causal_dtwin.detection.threshold import estimate_threshold
from causal_dtwin.evaluation.metrics import precision_recall_f1


def detect_lit101_anomalies(
    context: Lit101BaselineContext,
    predictions: pd.DataFrame,
    calibration_residuals: pd.Series,
) -> DetectionResult:
    """拟合 residual 阈值检测器，并标注攻击窗口中的异常点。"""
    detection_cfg = context.config.get("detection", {})
    # 第一层阈值来自 normal calibration residual，代表训练期正常工况。
    detector = ResidualThresholdDetector(
        method=str(detection_cfg.get("threshold_method", "quantile")),
        quantile=float(detection_cfg.get("quantile", 0.995)),
        threshold_scale=float(detection_cfg.get("threshold_scale", 1.0)),
    ).fit(calibration_residuals)
    # 第二层 warmup 阈值来自攻击窗口前段，缓解训练集和测试窗口工况差异。
    detector.threshold_ = apply_warmup_threshold(predictions["residual"], detector.threshold_, detection_cfg)

    result = predictions.copy()
    # 点级检测：residual > threshold 即为异常。
    result["is_anomaly"] = detector.predict(result["residual"]).to_numpy()
    label_column = context.config["data"]["label_column"]
    if label_column in result.columns:
        result["true_attack"] = result[label_column].astype(str).eq("Attack")
        metrics = precision_recall_f1(result["true_attack"], result["is_anomaly"])
    else:
        result["true_attack"] = False
        metrics = {}

    timestamp_column = context.config["data"]["timestamp_column"]
    timestamps = result[timestamp_column] if timestamp_column in result.columns else None
    # 事件级检测：把连续异常点合并，过滤孤立尖峰。
    events = events_to_frame(
        result["is_anomaly"],
        residuals=result["residual"],
        timestamps=timestamps,
        min_length=int(detection_cfg.get("min_event_length", 5)),
    )
    return DetectionResult(detector=detector, predictions=result, events=events, metrics=metrics)


def apply_warmup_threshold(
    residuals: pd.Series,
    base_threshold: float | None,
    detection_cfg: dict[str, Any],
) -> float:
    """合并训练期阈值和本地 warmup 阈值。"""
    if base_threshold is None:
        raise RuntimeError("Base detector threshold is not fitted.")
    warmup_points = int(detection_cfg.get("warmup_calibration_points") or 0)
    if warmup_points <= 0:
        return float(base_threshold)
    # 默认取攻击窗口最前面的若干点作为局部背景，通常来自 padding_before_seconds。
    warmup = residuals.head(min(warmup_points, len(residuals))).dropna()
    if len(warmup) < 10:
        return float(base_threshold)

    warmup_threshold = estimate_threshold(
        warmup,
        method=str(detection_cfg.get("threshold_method", "quantile")),
        quantile=float(detection_cfg.get("quantile", 0.995)),
        scale=float(detection_cfg.get("threshold_scale", 1.0)),
    )
    mode = str(detection_cfg.get("warmup_threshold_mode", "min")).lower()
    if mode == "local":
        return float(warmup_threshold)
    if mode == "max":
        return float(max(base_threshold, warmup_threshold))
    return float(min(base_threshold, warmup_threshold))

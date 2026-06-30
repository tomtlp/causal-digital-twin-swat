"""LIT101 baseline 的产物输出阶段。"""

from __future__ import annotations

from pathlib import Path

import joblib

from causal_dtwin.baseline.context import DetectionResult, Lit101BaselineContext, TwinTrainingResult
from causal_dtwin.baseline.visualization import (
    save_event_timeline,
    save_input_distribution_plot,
    save_input_signal_overview,
    save_prediction_overlay,
    save_root_cause_bar,
)
from causal_dtwin.evaluation.lit101_report import write_text_report
from causal_dtwin.evaluation.plots import save_residual_plot
from causal_dtwin.graph.visualization import save_graph_plot
from causal_dtwin.utils.config import resolve_project_path


def write_lit101_artifacts(
    context: Lit101BaselineContext,
    training: TwinTrainingResult,
    detection: DetectionResult,
    root_cause_scores,
) -> dict[str, Path]:
    """保存模型、CSV、文本报告和图表。"""
    outputs = context.config.get("outputs", {})
    model_dir = resolve_project_path(outputs.get("model_dir", "outputs/models"), context.project_root)
    figure_dir = resolve_project_path(outputs.get("figure_dir", "outputs/figures"), context.project_root)
    report_dir = resolve_project_path(outputs.get("report_dir", "outputs/reports"), context.project_root)
    for path in [model_dir, figure_dir, report_dir]:
        path.mkdir(parents=True, exist_ok=True)

    # 所有 baseline 产物集中在这里命名，便于后续统一调整输出结构。
    paths = {
        "model": model_dir / "lit101_twin_bundle.joblib",
        "predictions": report_dir / "lit101_predictions.csv",
        "events": report_dir / "lit101_events.csv",
        "root_cause": report_dir / "lit101_root_cause.csv",
        "report": report_dir / "lit101_report.txt",
        "residual_plot": figure_dir / "lit101_residuals.png",
        "graph_plot": figure_dir / "stage1_causal_graph.png",
        "input_signals_plot": figure_dir / "stage1_input_signals.png",
        "input_distributions_plot": figure_dir / "stage1_input_distributions.png",
        "prediction_plot": figure_dir / "lit101_prediction_overlay.png",
        "event_timeline_plot": figure_dir / "lit101_event_timeline.png",
        "root_cause_plot": figure_dir / "lit101_root_cause_scores.png",
    }

    # 模型 bundle 保存 estimator、阈值和特征名，方便后续离线复查或复用。
    joblib.dump(
        {
            "estimator": training.twin.estimator,
            "threshold": detection.detector.threshold_,
            "variables": context.variables,
            "feature_columns": training.feature_columns,
            "config": context.config,
            "calibration_residuals": training.calibration_residuals,
        },
        paths["model"],
    )
    detection.predictions.to_csv(paths["predictions"], index=False)
    detection.events.to_csv(paths["events"], index=False)
    root_cause_scores.to_csv(paths["root_cause"], index=False)

    timestamp_column = context.config["data"]["timestamp_column"]
    label_column = context.config["data"]["label_column"]
    # 输出图表分成输入侧、预测输出侧、事件侧和根因侧，便于论文复现实验检查。
    save_residual_plot(
        detection.predictions["residual"],
        threshold=float(detection.detector.threshold_),
        output_path=paths["residual_plot"],
        is_anomaly=detection.predictions["is_anomaly"],
        true_attack=detection.predictions["true_attack"],
    )
    save_graph_plot(context.graph, paths["graph_plot"])
    save_input_signal_overview(context.attack_df, context.variables, timestamp_column, label_column, paths["input_signals_plot"])
    save_input_distribution_plot(context.normal_train, context.attack_df, context.variables, label_column, paths["input_distributions_plot"])
    save_prediction_overlay(detection.predictions, timestamp_column, paths["prediction_plot"])
    save_event_timeline(detection.events, paths["event_timeline_plot"])
    save_root_cause_bar(root_cause_scores, paths["root_cause_plot"])
    write_text_report(paths["report"], report_lines(context, detection, root_cause_scores))
    return paths


def report_lines(context: Lit101BaselineContext, detection: DetectionResult, root_cause_scores) -> list[str]:
    """生成简短文本报告内容。"""
    top_root = "N/A" if root_cause_scores.empty else str(root_cause_scores.iloc[0]["variable"])
    lines = [
        "LIT101 causal digital twin reproduction report",
        f"data_source: {context.source}",
        f"threshold: {detection.detector.threshold_:.6f}",
        f"detected_events: {len(detection.events)}",
        f"top_root_cause: {top_root}",
    ]
    for key in ["precision", "recall", "f1", "tp", "fp", "fn", "tn"]:
        if key in detection.metrics:
            lines.append(f"{key}: {detection.metrics[key]:.6f}")
    return lines

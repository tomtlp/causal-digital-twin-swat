"""LIT101 baseline 对外入口。

真正的 baseline 实现在 ``causal_dtwin.baseline`` 包中。
本文件只保留稳定的脚本入口和向后兼容别名，方便后续重构时不改命令行脚本。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from causal_dtwin.baseline.artifacts import write_lit101_artifacts
from causal_dtwin.baseline.data import (
    all_variables,
    attack_start_end,
    build_lit101_context,
    focus_attack_window,
    load_configured_graph,
    load_lit101_frames,
    metadata_columns_from_config,
    optional_int,
    prediction_feature_columns,
    prepare_stage1_dataset,
    synthetic_frames,
)
from causal_dtwin.baseline.detection import apply_warmup_threshold, detect_lit101_anomalies
from causal_dtwin.baseline.modeling import predict_attack_window, train_lit101_twin
from causal_dtwin.baseline.root_cause import score_lit101_root_causes, select_event_window


def run_lit101_pipeline(config_path: str | Path, force_synthetic: bool = False) -> dict[str, Any]:
    """运行 LIT101 baseline：数据 -> 模型 -> 检测 -> 根因 -> 输出。"""
    # 1. 构建上下文：读取配置、数据、专家图，并切分 normal train/calibration。
    context = build_lit101_context(config_path, force_synthetic=force_synthetic)
    # 2. 在 normal 数据上训练 LIT101 局部数字孪生。
    training = train_lit101_twin(context)
    # 3. 在 attack 窗口上预测 LIT101，并计算 prediction residual。
    predictions = predict_attack_window(context, training)
    # 4. 根据 calibration residual 和 warmup residual 做阈值检测。
    detection = detect_lit101_anomalies(context, predictions, training.calibration_residuals)
    # 5. 在最严重异常事件窗口内做根因排序。
    root_cause_scores = score_lit101_root_causes(context, detection.predictions, detection.events)
    # 6. 写入模型、CSV、文本报告和所有可视化图表。
    artifacts = write_lit101_artifacts(context, training, detection, root_cause_scores)
    return {
        "source": context.source,
        "metrics": detection.metrics,
        "threshold": detection.detector.threshold_,
        "events": detection.events,
        "root_cause_scores": root_cause_scores,
        "artifacts": artifacts,
    }


# 向后兼容别名：早期脚本和部分模块仍从 pipeline.lit101 导入这些函数。
_all_variables = all_variables
_attack_start_end = attack_start_end
_apply_warmup_threshold = apply_warmup_threshold
_load_graph = load_configured_graph
_metadata_columns = metadata_columns_from_config
_optional_int = optional_int
_prediction_feature_columns = prediction_feature_columns
_score_root_causes = score_lit101_root_causes
_select_event_window = select_event_window
_synthetic_frames = synthetic_frames

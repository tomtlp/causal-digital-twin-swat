"""Phase III：模型验证编排逻辑。

这一阶段不重新学习图，也不重新定义结构方程，而是回答三个问题：
1. 学到的 SCM 图和手工专家图差多少；
2. 各节点机制在时间外推切分上是否稳定；
3. 把 LIT101 攻击窗口当作“自然实验”时，MCAI 是否能明显升高并触发事件。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from causal_dtwin.baseline.data import focus_attack_window, load_lit101_frames
from causal_dtwin.data.split import sequential_train_calibration_split
from causal_dtwin.detection.events import events_to_frame
from causal_dtwin.discovery.graph_compare import compare_graphs
from causal_dtwin.evaluation.metrics import precision_recall_f1
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.monitoring.mcai import compute_mcai, fit_mcai_threshold
from causal_dtwin.scm.estimation import resolve_scm_graph_path
from causal_dtwin.scm.structural_model import StructuralCausalModel
from causal_dtwin.utils.config import resolve_project_path
from causal_dtwin.validation.intervention_tests import residual_shift_test
from causal_dtwin.validation.temporal_cv import validate_scm_temporal
from causal_dtwin.validation.visualization import save_natural_experiment_plot, save_temporal_cv_plot


def run_phase3_validation(
    config: dict[str, Any],
    project_root: Path,
    graph_path: str | Path | None = None,
    force_synthetic: bool = False,
) -> dict[str, Any]:
    """运行 Phase III，并把报告、CSV 和图表保存到 outputs 目录。"""
    resolved_graph_path = resolve_validation_graph_path(config, project_root, graph_path)
    graph = build_digraph(load_graph_config(resolved_graph_path))
    graph_variables = [str(node) for node in graph.nodes]
    normal_df, attack_df, source = load_lit101_frames(
        config,
        project_root,
        force_synthetic=force_synthetic,
        variables=graph_variables,
    )
    attack_df = focus_attack_window(config, project_root, attack_df)

    val_cfg = config.get("validation", {})
    sample_limit = val_cfg.get("sample_limit") or config.get("scm", {}).get("sample_limit")
    if sample_limit:
        normal_df = normal_df.head(int(sample_limit)).copy()

    graph_metrics = validate_graph_structure(config, project_root, graph)
    temporal_cv = validate_temporal(config, normal_df, graph)
    natural = validate_natural_experiment(config, normal_df, attack_df, graph)
    artifacts = write_phase3_artifacts(
        config=config,
        project_root=project_root,
        source=source,
        graph_path=resolved_graph_path,
        graph_metrics=graph_metrics,
        temporal_cv=temporal_cv,
        natural=natural,
    )
    return {
        "source": source,
        "graph_path": resolved_graph_path,
        "graph_metrics": graph_metrics,
        "temporal_cv": temporal_cv,
        "natural_experiment": natural,
        "artifacts": artifacts,
    }


def validate_graph_structure(config: dict[str, Any], project_root: Path, graph) -> dict[str, Any]:
    """把当前 SCM 使用的图和专家手工图做结构比较。"""
    reference_path = resolve_project_path(
        config.get("validation", {}).get("reference_graph_path", config["graph"]["path"]),
        project_root,
    )
    reference = build_digraph(load_graph_config(reference_path))
    return compare_graphs(reference, graph)


def resolve_validation_graph_path(config: dict[str, Any], project_root: Path, graph_path: str | Path | None = None) -> Path:
    """解析 Phase III 使用的 DAG，优先级为命令行 > validation.graph_path > scm.graph_path > 手工图。"""
    if graph_path:
        return resolve_project_path(graph_path, project_root)
    validation_graph = config.get("validation", {}).get("graph_path")
    if validation_graph:
        candidate = resolve_project_path(validation_graph, project_root)
        if candidate.exists():
            return candidate
    return resolve_scm_graph_path(config, project_root)


def validate_temporal(config: dict[str, Any], normal_df: pd.DataFrame, graph) -> pd.DataFrame:
    """用 expanding-window 时间切分验证各节点机制的外推表现。"""
    scm_cfg = config.get("scm", {})
    val_cfg = config.get("validation", {})
    return validate_scm_temporal(
        normal_df,
        graph=graph,
        input_window=int(scm_cfg.get("input_window", 5)),
        continuous_model=str(scm_cfg.get("continuous_model", "random_forest")),
        actuator_model=str(scm_cfg.get("actuator_model", "logistic")),
        n_splits=int(val_cfg.get("n_splits", 3)),
        min_train_size=int(val_cfg.get("min_train_size", 20000)),
        random_state=int(config.get("experiment", {}).get("random_seed", 42)),
    )


def validate_natural_experiment(config: dict[str, Any], normal_df: pd.DataFrame, attack_df: pd.DataFrame, graph) -> dict[str, Any]:
    """把攻击片段视作自然实验，检查 MCAI 是否能从正常基线中跳出来。"""
    if not bool(config.get("validation", {}).get("natural_experiment", True)):
        return {"enabled": False}

    scm_cfg = config.get("scm", {})
    monitor_cfg = config.get("monitoring", {})
    train_fraction = float(config.get("data", {}).get("train_fraction", 0.7))
    train_df, calibration_df = sequential_train_calibration_split(normal_df, train_fraction=train_fraction)

    scm = StructuralCausalModel(
        graph=graph,
        input_window=int(scm_cfg.get("input_window", 5)),
        continuous_model=str(scm_cfg.get("continuous_model", "random_forest")),
        actuator_model=str(scm_cfg.get("actuator_model", "logistic")),
        random_state=int(config.get("experiment", {}).get("random_seed", 42)),
    ).fit(train_df)

    aggregate = str(config.get("validation", {}).get("mcai_aggregate", "max"))
    calibration_mcai = compute_mcai(scm.residual_table(calibration_df), aggregate=aggregate)
    threshold = fit_mcai_threshold(
        calibration_mcai,
        method=str(monitor_cfg.get("threshold_method", "quantile")),
        quantile=float(monitor_cfg.get("quantile", 0.995)),
    )

    attack_residuals = scm.residual_table(attack_df)
    attack_scores = attack_residuals.copy()
    attack_scores["mcai"] = compute_mcai(attack_residuals, aggregate=aggregate)
    attack_scores["is_anomaly"] = attack_scores["mcai"].gt(threshold)

    timestamp_column = config["data"]["timestamp_column"]
    label_column = config["data"]["label_column"]
    meta = attack_df.loc[attack_scores.index, [timestamp_column, label_column]].reset_index(drop=True)
    attack_scores = pd.concat([meta, attack_scores.reset_index(drop=True)], axis=1)
    attack_scores["true_attack"] = attack_scores[label_column].astype(str).eq("Attack")

    metrics = precision_recall_f1(attack_scores["true_attack"], attack_scores["is_anomaly"])
    events = events_to_frame(
        attack_scores["is_anomaly"],
        residuals=attack_scores["mcai"],
        timestamps=attack_scores[timestamp_column],
        min_length=int(monitor_cfg.get("min_event_length", 5)),
    )
    shift = residual_shift_test(
        calibration_mcai,
        attack_scores.loc[attack_scores["true_attack"], "mcai"],
    )
    return {
        "enabled": True,
        "threshold": threshold,
        "metrics": metrics,
        "events": events,
        "scores": attack_scores,
        "shift": shift,
    }


def write_phase3_artifacts(
    config: dict[str, Any],
    project_root: Path,
    source: str,
    graph_path: Path,
    graph_metrics: dict[str, Any],
    temporal_cv: pd.DataFrame,
    natural: dict[str, Any],
) -> dict[str, Path]:
    """保存 Phase III 的验证产物。"""
    outputs = config.get("outputs", {})
    report_dir = resolve_project_path(outputs.get("report_dir", "outputs/reports"), project_root)
    figure_dir = resolve_project_path(outputs.get("figure_dir", "outputs/figures"), project_root)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "graph_metrics": report_dir / "stage1_phase3_graph_metrics.json",
        "temporal_cv": report_dir / "stage1_phase3_temporal_cv.csv",
        "natural_scores": report_dir / "stage1_phase3_natural_experiment_scores.csv",
        "natural_events": report_dir / "stage1_phase3_natural_experiment_events.csv",
        "natural_summary": report_dir / "stage1_phase3_natural_experiment_summary.json",
        "report": report_dir / "stage1_phase3_validation_report.txt",
        "temporal_cv_plot": figure_dir / "stage1_phase3_temporal_cv.png",
        "natural_plot": figure_dir / "stage1_phase3_natural_experiment_mcai.png",
    }
    paths["graph_metrics"].write_text(json.dumps(graph_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    temporal_cv.to_csv(paths["temporal_cv"], index=False)
    save_temporal_cv_plot(temporal_cv, paths["temporal_cv_plot"])

    if natural.get("enabled"):
        natural["scores"].to_csv(paths["natural_scores"], index=False)
        natural["events"].to_csv(paths["natural_events"], index=False)
        summary = {
            "threshold": natural["threshold"],
            "metrics": natural["metrics"],
            "shift": natural["shift"],
            "events": len(natural["events"]),
        }
        paths["natural_summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        save_natural_experiment_plot(natural["scores"], natural["threshold"], paths["natural_plot"])

    paths["report"].write_text(
        format_phase3_report(source, graph_path, graph_metrics, temporal_cv, natural),
        encoding="utf-8",
    )
    return paths


def format_phase3_report(
    source: str,
    graph_path: Path,
    graph_metrics: dict[str, Any],
    temporal_cv: pd.DataFrame,
    natural: dict[str, Any],
) -> str:
    """生成便于阅读的 Phase III 文本报告。"""
    lines = [
        "Phase III: Model Validation Report",
        f"data_source: {source}",
        f"graph_path: {graph_path}",
        "",
        "Graph validation:",
        f"- edge_precision: {graph_metrics['edge_precision']:.6f}",
        f"- edge_recall: {graph_metrics['edge_recall']:.6f}",
        f"- edge_f1: {graph_metrics['edge_f1']:.6f}",
        f"- structural_hamming_distance: {graph_metrics['structural_hamming_distance']:.0f}",
        "",
        "Temporal CV calibration summary:",
    ]
    validation = temporal_cv.loc[temporal_cv["split"].eq("calibration")]
    for node, group in validation.groupby("node"):
        mean_norm = group["mean_normalized_residual"].mean()
        if "r2" in group and group["r2"].notna().any():
            lines.append(
                f"- {node}: r2={group['r2'].mean():.6f} +/- {group['r2'].std(ddof=0):.6f}, "
                f"mean_norm_resid={mean_norm:.6f}"
            )
        elif "accuracy" in group and group["accuracy"].notna().any():
            lines.append(
                f"- {node}: accuracy={group['accuracy'].mean():.6f} +/- {group['accuracy'].std(ddof=0):.6f}, "
                f"mean_norm_resid={mean_norm:.6f}"
            )
        else:
            lines.append(f"- {node}: mean_norm_resid={mean_norm:.6f}")

    if natural.get("enabled"):
        metrics = natural["metrics"]
        shift = natural["shift"]
        lines.extend(
            [
                "",
                "Natural experiment validation:",
                f"- threshold: {natural['threshold']:.6f}",
                f"- events: {len(natural['events'])}",
                f"- precision: {metrics['precision']:.6f}",
                f"- recall: {metrics['recall']:.6f}",
                f"- f1: {metrics['f1']:.6f}",
                f"- normal_mean_mcai: {shift['normal_mean']:.6f}",
                f"- event_mean_mcai: {shift['event_mean']:.6f}",
                f"- mean_shift: {shift['mean_shift']:.6f}",
            ]
        )
    return "\n".join(lines) + "\n"

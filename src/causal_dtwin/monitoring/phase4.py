"""Phase IV：实时因果监控编排逻辑。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
import pandas as pd

from causal_dtwin.baseline.data import focus_attack_window, load_lit101_frames
from causal_dtwin.data.split import sequential_train_calibration_split
from causal_dtwin.detection.events import events_to_frame
from causal_dtwin.evaluation.metrics import precision_recall_f1
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.monitoring.mcai import compute_mcai, fit_mcai_threshold, rolling_mcai
from causal_dtwin.monitoring.visualization import save_mcai_stream_plot, save_root_cause_plot
from causal_dtwin.report.counterfactual_plan import three_step_defense_plan
from causal_dtwin.report.security_report import write_security_report
from causal_dtwin.scm.estimation import run_scm_estimation
from causal_dtwin.utils.config import resolve_project_path


def run_phase4_monitoring(
    config: dict[str, Any],
    project_root: Path,
    model_path: str | Path | None = None,
    force_synthetic: bool = False,
    retrain_if_missing: bool = False,
) -> dict[str, Any]:
    """使用已经训练好的 SCM 运行 Phase IV 因果监控。"""
    scm, graph, loaded_model_path = load_or_train_scm(
        config=config,
        project_root=project_root,
        model_path=model_path,
        force_synthetic=force_synthetic,
        retrain_if_missing=retrain_if_missing,
    )
    graph_variables = [str(node) for node in graph.nodes]
    normal_df, attack_df, source = load_lit101_frames(
        config,
        project_root,
        force_synthetic=force_synthetic,
        variables=graph_variables,
    )
    attack_df = focus_attack_window(config, project_root, attack_df)

    mon_cfg = config.get("monitoring", {})
    sample_limit = mon_cfg.get("sample_limit")
    if sample_limit:
        normal_df = normal_df.head(int(sample_limit)).copy()

    train_fraction = float(config.get("data", {}).get("train_fraction", 0.7))
    _, calibration_df = sequential_train_calibration_split(normal_df, train_fraction=train_fraction)
    aggregate = str(mon_cfg.get("mcai_aggregate", config.get("validation", {}).get("mcai_aggregate", "topology")))

    calibration_residuals = scm.residual_table(calibration_df)
    attack_residuals = scm.residual_table(attack_df)
    if calibration_residuals.empty or attack_residuals.empty:
        raise ValueError("SCM 没有可用于监控的机制残差。请检查图是否包含有父节点的变量，以及数据列是否完整。")
    scores, threshold_info = score_multiscale_mcai(
        calibration_residuals=calibration_residuals,
        attack_residuals=attack_residuals,
        graph=graph,
        aggregate=aggregate,
        monitor_config=mon_cfg,
    )

    result = attach_metadata(config, attack_df, scores)
    metrics = precision_recall_f1(result["true_attack"], result["is_anomaly"])
    events = events_to_frame(
        result["is_anomaly"],
        residuals=result["mcai"],
        timestamps=result[config["data"]["timestamp_column"]],
        min_length=int(mon_cfg.get("min_event_length", 5)),
    )
    residual_columns = [column for column in attack_residuals.columns if column in result.columns]
    root_causes = rank_root_causes(
        config=config,
        scm=scm,
        graph=graph,
        calibration_df=calibration_df,
        monitored=result,
        events=events,
        residual_columns=residual_columns,
        aggregate=aggregate,
    )
    summary = {
        "source": source,
        "model_path": str(loaded_model_path),
        "aggregate": aggregate,
        "threshold": threshold_info.get("primary_threshold"),
        "thresholds": threshold_info,
        "metrics": metrics,
        "events": len(events),
        "top_root_cause": "unknown" if root_causes.empty else str(root_causes.iloc[0]["variable"]),
    }
    artifacts = write_phase4_artifacts(
        config=config,
        project_root=project_root,
        summary=summary,
        result=result,
        events=events,
        root_causes=root_causes,
        threshold=float(threshold_info.get("primary_threshold", 0.0)),
    )
    return {
        "source": source,
        "model_path": loaded_model_path,
        "threshold": float(threshold_info.get("primary_threshold", 0.0)),
        "thresholds": threshold_info,
        "metrics": metrics,
        "events": events,
        "scores": result,
        "root_causes": root_causes,
        "summary": summary,
        "artifacts": artifacts,
    }


def score_multiscale_mcai(
    calibration_residuals: pd.DataFrame,
    attack_residuals: pd.DataFrame,
    graph: nx.DiGraph,
    aggregate: str,
    monitor_config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """按论文 Eq.(20) 和 Eq.(31) 计算多尺度 MCAI 与投票结果。"""
    threshold_method = str(monitor_config.get("threshold_method", "quantile"))
    quantile = float(monitor_config.get("quantile", 0.995))
    base_calibration = compute_mcai(calibration_residuals, aggregate=aggregate, graph=graph)
    base_attack = compute_mcai(attack_residuals, aggregate=aggregate, graph=graph)

    result = attack_residuals.copy()
    result["mcai"] = base_attack

    if not bool(monitor_config.get("multi_scale", True)):
        threshold = fit_mcai_threshold(base_calibration, method=threshold_method, quantile=quantile)
        result["is_anomaly"] = result["mcai"].gt(threshold)
        return result, {"primary_threshold": float(threshold), "multi_scale": False}

    windows = [int(value) for value in monitor_config.get("windows", [5, 10, 20])]
    weights = [float(value) for value in monitor_config.get("window_weights", [0.5, 0.3, 0.2])]
    if len(weights) != len(windows):
        weights = [1.0 / len(windows)] * len(windows)
    rolling_mode = str(monitor_config.get("rolling_mode", "mean"))
    min_votes = int(monitor_config.get("min_votes", 2 if len(windows) >= 2 else 1))

    vote_count = pd.Series(0, index=result.index, dtype=int)
    weighted_vote_score = pd.Series(0.0, index=result.index)
    thresholds: dict[str, Any] = {"multi_scale": True, "windows": windows, "window_weights": weights, "min_votes": min_votes}
    for window, weight in zip(windows, weights):
        calibration_tau = rolling_mcai(base_calibration, window=window, mode=rolling_mode)
        attack_tau = rolling_mcai(base_attack, window=window, mode=rolling_mode)
        threshold = fit_mcai_threshold(calibration_tau, method=threshold_method, quantile=quantile)
        flag = attack_tau.gt(threshold)
        result[f"mcai_tau{window}"] = attack_tau
        result[f"is_anomaly_tau{window}"] = flag
        vote_count = vote_count + flag.astype(int)
        weighted_vote_score = weighted_vote_score + weight * flag.astype(float)
        thresholds[f"threshold_tau{window}"] = float(threshold)

    result["vote_count"] = vote_count
    result["weighted_vote_score"] = weighted_vote_score
    result["is_anomaly"] = vote_count.ge(min_votes)
    thresholds["primary_threshold"] = float(thresholds[f"threshold_tau{windows[0]}"])
    return result, thresholds


def load_or_train_scm(
    config: dict[str, Any],
    project_root: Path,
    model_path: str | Path | None,
    force_synthetic: bool,
    retrain_if_missing: bool,
):
    """优先加载 Phase II 保存的 SCM；必要时按参数允许重新训练。"""
    resolved_model_path = resolve_model_path(config, project_root, model_path)
    if resolved_model_path.exists():
        bundle = joblib.load(resolved_model_path)
        scm = bundle["scm"] if isinstance(bundle, dict) and "scm" in bundle else bundle
        graph_path = bundle.get("graph_path") if isinstance(bundle, dict) else None
        if hasattr(scm, "graph"):
            graph = scm.graph
        elif graph_path:
            graph = build_digraph(load_graph_config(resolve_project_path(graph_path, project_root)))
        else:
            raise ValueError("已加载的 SCM 模型中没有 graph，模型包也没有 graph_path。")
        return scm, graph, resolved_model_path

    if not retrain_if_missing:
        raise FileNotFoundError(
            f"找不到已训练 SCM 模型：{resolved_model_path}。请先运行 scripts/train_stage1_scm.py，"
            "或在 Phase IV 命令中加入 --retrain-if-missing。"
        )
    result = run_scm_estimation(config, project_root, force_synthetic=force_synthetic)
    return result["scm"], result["scm"].graph, result["artifacts"]["model"]


def resolve_model_path(config: dict[str, Any], project_root: Path, model_path: str | Path | None = None) -> Path:
    """解析 Phase IV 使用的 SCM 模型路径。"""
    if model_path:
        return resolve_project_path(model_path, project_root)
    configured = config.get("monitoring", {}).get("model_path")
    if configured:
        return resolve_project_path(configured, project_root)
    model_dir = resolve_project_path(config.get("outputs", {}).get("model_dir", "outputs/models"), project_root)
    return model_dir / "stage1_scm.joblib"


def attach_metadata(config: dict[str, Any], attack_df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """把时间戳、标签、原始变量和真实攻击标记接回监控分数表。

    `scores` 中的机制残差列与变量同名。为避免根因定位时把残差误当作
    原始传感器值，原始过程变量统一加 `raw__` 前缀保存。
    """
    timestamp_column = config["data"]["timestamp_column"]
    label_column = config["data"]["label_column"]
    meta = attack_df.loc[scores.index, [timestamp_column, label_column]].reset_index(drop=True)
    metadata_columns = {timestamp_column, label_column}
    raw_columns = [column for column in attack_df.columns if column not in metadata_columns]
    raw = attack_df.loc[scores.index, raw_columns].reset_index(drop=True)
    raw = raw.rename(columns={column: f"raw__{column}" for column in raw.columns})
    result = pd.concat([meta, raw, scores.reset_index(drop=True)], axis=1)
    result["true_attack"] = result[label_column].astype(str).eq("Attack")
    return result


def rank_root_causes(
    config: dict[str, Any],
    scm,
    graph: nx.DiGraph,
    calibration_df: pd.DataFrame,
    monitored: pd.DataFrame,
    events: pd.DataFrame,
    residual_columns: list[str],
    aggregate: str,
) -> pd.DataFrame:
    """用机制残差、数值漂移和显式 do-intervention 对根因候选排序。"""
    event_df = select_monitoring_event(monitored, events)
    if event_df.empty:
        event_df = monitored.loc[monitored["is_anomaly"]].copy()
    if event_df.empty:
        return empty_root_cause_frame()

    root_cfg = config.get("root_cause", {})
    if str(root_cfg.get("candidate_scope", "configured")).lower() == "graph":
        candidates = list(graph.nodes)
    else:
        candidates = root_cfg.get("candidates") or list(graph.nodes)
    target = str(config.get("target", "LIT101"))
    rows = []
    for candidate in candidates:
        mechanism_score = mechanism_residual_score(candidate, event_df, residual_columns)
        downstream_score = downstream_residual_score(candidate, graph, event_df, residual_columns)
        value_shift = value_shift_score(
            candidate,
            calibration_df,
            event_df,
            max_score=float(root_cfg.get("max_value_shift_score", 20.0)),
        )
        causal_effect = explicit_do_effect(candidate, scm, graph, calibration_df, event_df, aggregate)
        shapley_value = approximate_shapley(candidate, graph, event_df, residual_columns)
        score = 0.40 * causal_effect + 0.25 * downstream_score + 0.20 * value_shift + 0.15 * mechanism_score
        if mechanism_score <= 0 and downstream_score <= 0 and causal_effect <= 0:
            score *= float(root_cfg.get("source_only_weight", 0.35))
        if candidate == target:
            score *= float(config.get("root_cause", {}).get("target_prior_weight", 1.25))
        rows.append(
            {
                "variable": candidate,
                "score": float(score),
                "mechanism_score": float(mechanism_score),
                "downstream_residual_score": float(downstream_score),
                "value_shift_score": float(value_shift),
                "causal_effect": float(causal_effect),
                "shapley_value": float(shapley_value),
            }
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def select_monitoring_event(monitored: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """选择 MCAI 均值最高的异常事件作为根因定位窗口。"""
    if events.empty:
        return pd.DataFrame()
    best = events.sort_values(["mean_residual", "length"], ascending=False).iloc[0]
    return monitored.iloc[int(best["start_pos"]) : int(best["end_pos"]) + 1].copy()


def explicit_do_effect(candidate: str, scm, graph: nx.DiGraph, calibration_df: pd.DataFrame, event_df: pd.DataFrame, aggregate: str) -> float:
    """显式执行 do(candidate=value)，比较异常值和正常基线值对 MCAI 的影响。"""
    raw_event_df = event_raw_frame(event_df, variables=[str(node) for node in graph.nodes])
    if candidate not in raw_event_df.columns or candidate not in calibration_df.columns:
        return 0.0
    normal_value = pd.to_numeric(calibration_df[candidate], errors="coerce").median()
    anomalous_value = pd.to_numeric(raw_event_df[candidate], errors="coerce").median()
    if pd.isna(normal_value) or pd.isna(anomalous_value):
        return 0.0

    normal_intervened = apply_do_intervention(raw_event_df, candidate, float(normal_value))
    anomalous_intervened = apply_do_intervention(raw_event_df, candidate, float(anomalous_value))
    normal_mcai = compute_mcai(scm.residual_table(normal_intervened), aggregate=aggregate, graph=graph)
    anomalous_mcai = compute_mcai(scm.residual_table(anomalous_intervened), aggregate=aggregate, graph=graph)
    if normal_mcai.empty or anomalous_mcai.empty:
        return 0.0
    normal_score = normal_mcai.mean()
    anomalous_score = anomalous_mcai.mean()
    return max(float(anomalous_score - normal_score), 0.0)


def apply_do_intervention(df: pd.DataFrame, variable: str, value: float) -> pd.DataFrame:
    """把变量强制设置为给定值，作为 SCM 重新打分的显式 do 操作。"""
    result = df.copy()
    if variable in result.columns:
        result[variable] = value
    return result


def event_raw_frame(event_df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """从监控表还原 SCM 需要的原始过程变量窗口。"""
    data = {}
    for variable in variables:
        raw_column = f"raw__{variable}"
        if raw_column in event_df.columns:
            data[variable] = event_df[raw_column]
        elif variable in event_df.columns:
            data[variable] = event_df[variable]
    return pd.DataFrame(data, index=event_df.index)


def mechanism_residual_score(candidate: str, event_df: pd.DataFrame, residual_columns: list[str]) -> float:
    """候选变量自身有结构机制时，直接使用该机制残差。"""
    if candidate not in residual_columns:
        return 0.0
    return float(event_df[candidate].mean())


def downstream_residual_score(candidate: str, graph: nx.DiGraph, event_df: pd.DataFrame, residual_columns: list[str]) -> float:
    """统计候选变量下游机制的异常强度，距离越远权重越小。"""
    values = []
    for node in residual_columns:
        if candidate == node:
            distance = 0
        elif candidate in graph and node in graph and nx.has_path(graph, candidate, node):
            distance = nx.shortest_path_length(graph, candidate, node)
        else:
            continue
        values.append(float(event_df[node].mean()) / (1.0 + 0.5 * distance))
    return float(sum(values)) if values else 0.0


def value_shift_score(
    candidate: str,
    calibration_df: pd.DataFrame,
    event_df: pd.DataFrame,
    max_score: float | None = 20.0,
) -> float:
    """计算事件窗口和正常校准窗口之间的鲁棒数值漂移。"""
    event_column = f"raw__{candidate}" if f"raw__{candidate}" in event_df.columns else candidate
    if candidate not in calibration_df.columns or event_column not in event_df.columns:
        return 0.0
    baseline = pd.to_numeric(calibration_df[candidate], errors="coerce").dropna()
    event = pd.to_numeric(event_df[event_column], errors="coerce").dropna()
    if baseline.empty or event.empty:
        return 0.0
    scale = max(float((baseline - baseline.median()).abs().median()) * 1.4826, float(baseline.std(ddof=0)), 1e-9)
    score = abs(float(event.median()) - float(baseline.median())) / scale
    if max_score is not None and max_score > 0:
        score = min(score, max_score)
    return score


def counterfactual_effect(
    candidate: str,
    graph: nx.DiGraph,
    event_df: pd.DataFrame,
    residual_columns: list[str],
    aggregate: str,
) -> float:
    """保留旧接口：把候选影响到的机制残差置零后观察 MCAI 下降。"""
    if not residual_columns:
        return 0.0
    residuals = event_df[residual_columns].copy()
    original = aggregate_frame(residuals, aggregate)
    affected = affected_mechanisms(candidate, graph, residual_columns)
    if not affected:
        return 0.0
    intervened = residuals.copy()
    for column in affected:
        intervened[column] = 0.0
    return float((original - aggregate_frame(intervened, aggregate)).mean())


def approximate_shapley(candidate: str, graph: nx.DiGraph, event_df: pd.DataFrame, residual_columns: list[str]) -> float:
    """用候选影响范围内的机制残差占比近似 Shapley 贡献。"""
    total = float(event_df[residual_columns].sum(axis=1).mean()) if residual_columns else 0.0
    if total <= 0:
        return 0.0
    affected = affected_mechanisms(candidate, graph, residual_columns)
    contribution = float(event_df[affected].sum(axis=1).mean()) if affected else 0.0
    return contribution / total


def affected_mechanisms(candidate: str, graph: nx.DiGraph, residual_columns: list[str]) -> list[str]:
    """返回候选变量可能影响到的结构机制残差列。"""
    result = []
    for node in residual_columns:
        if candidate == node or (candidate in graph and node in graph and nx.has_path(graph, candidate, node)):
            result.append(node)
    return result


def aggregate_frame(frame: pd.DataFrame, aggregate: str) -> pd.Series:
    """按 Phase IV 配置聚合一组机制残差。"""
    if frame.empty:
        return pd.Series(dtype=float)
    if aggregate == "mean":
        return frame.mean(axis=1)
    if aggregate in {"topology", "weighted_sum"}:
        return frame.sum(axis=1)
    return frame.max(axis=1)


def empty_root_cause_frame() -> pd.DataFrame:
    """返回空的根因定位结果表。"""
    return pd.DataFrame(
        columns=[
            "variable",
            "score",
            "mechanism_score",
            "downstream_residual_score",
            "value_shift_score",
            "causal_effect",
            "shapley_value",
        ]
    )


def write_phase4_artifacts(
    config: dict[str, Any],
    project_root: Path,
    summary: dict[str, Any],
    result: pd.DataFrame,
    events: pd.DataFrame,
    root_causes: pd.DataFrame,
    threshold: float,
) -> dict[str, Path]:
    """保存 Phase IV 的 CSV、JSON、文本报告和图表。"""
    outputs = config.get("outputs", {})
    report_dir = resolve_project_path(outputs.get("report_dir", "outputs/reports"), project_root)
    figure_dir = resolve_project_path(outputs.get("figure_dir", "outputs/figures"), project_root)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(config.get("monitoring", {}).get("output_prefix", "stage1_phase4"))

    paths = {
        "scores": report_dir / f"{prefix}_mcai_scores.csv",
        "events": report_dir / f"{prefix}_mcai_events.csv",
        "root_causes": report_dir / f"{prefix}_root_cause.csv",
        "summary": report_dir / f"{prefix}_summary.json",
        "security_report": report_dir / f"{prefix}_security_report.txt",
        "mcai_plot": figure_dir / f"{prefix}_mcai_stream.png",
        "root_cause_plot": figure_dir / f"{prefix}_root_cause.png",
    }
    result.to_csv(paths["scores"], index=False)
    events.to_csv(paths["events"], index=False)
    root_causes.to_csv(paths["root_causes"], index=False)
    paths["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_mcai_stream_plot(result, threshold, paths["mcai_plot"])
    save_root_cause_plot(root_causes, paths["root_cause_plot"])

    top_root = summary["top_root_cause"]
    write_security_report(
        paths["security_report"],
        root_causes=root_causes,
        events=events,
        recommendations=three_step_defense_plan(top_root),
    )
    return paths

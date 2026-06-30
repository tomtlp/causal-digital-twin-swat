"""Phase II：SCM 估计编排逻辑。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from causal_dtwin.baseline.data import load_lit101_frames
from causal_dtwin.data.split import sequential_train_calibration_split
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.graph.visualization import save_graph_plot
from causal_dtwin.scm.metrics import evaluate_scm_mechanisms
from causal_dtwin.scm.structural_model import StructuralCausalModel
from causal_dtwin.scm.visualization import save_mechanism_performance_plot, save_residual_distribution_plot
from causal_dtwin.utils.config import resolve_project_path


def run_scm_estimation(
    config: dict[str, Any],
    project_root: Path,
    graph_path: str | Path | None = None,
    output_path: str | Path | None = None,
    force_synthetic: bool = False,
) -> dict[str, Any]:
    """运行 Phase II：从 DAG 到已参数化 SCM。"""
    scm_cfg = config.get("scm", {})
    resolved_graph_path = resolve_scm_graph_path(config, project_root, graph_path)
    graph = build_digraph(load_graph_config(resolved_graph_path))
    graph_variables = graph_variables_from_nodes(graph)
    normal_df, _, source = load_lit101_frames(
        config,
        project_root,
        force_synthetic=force_synthetic,
        variables=graph_variables,
    )
    if scm_cfg.get("sample_limit"):
        normal_df = normal_df.head(int(scm_cfg["sample_limit"])).copy()

    train_fraction = float(config.get("data", {}).get("train_fraction", 0.7))
    train_df, calibration_df = sequential_train_calibration_split(normal_df, train_fraction=train_fraction)

    scm = StructuralCausalModel(
        graph=graph,
        input_window=int(scm_cfg.get("input_window", 5)),
        continuous_model=str(scm_cfg.get("continuous_model", "random_forest")),
        actuator_model=str(scm_cfg.get("actuator_model", "logistic")),
        random_state=int(config.get("experiment", {}).get("random_seed", 42)),
    ).fit(train_df)

    parent_table = scm.parent_table()
    mechanism_table = scm.mechanism_table()
    performance = evaluate_scm_mechanisms(scm, train_df=train_df, calibration_df=calibration_df)
    prediction_details = collect_prediction_details(
        scm,
        train_df=train_df,
        calibration_df=calibration_df,
        max_rows=optional_int(scm_cfg.get("prediction_detail_limit")),
    )
    noise_summary = summarize_scm_noise(scm, train_df=train_df, calibration_df=calibration_df)
    artifacts = write_scm_artifacts(
        config=config,
        project_root=project_root,
        scm=scm,
        graph=graph,
        graph_path=resolved_graph_path,
        output_path=output_path,
        parent_table=parent_table,
        mechanism_table=mechanism_table,
        performance=performance,
        prediction_details=prediction_details,
        noise_summary=noise_summary,
        source=source,
    )
    return {
        "source": source,
        "scm": scm,
        "graph_path": resolved_graph_path,
        "variables": graph_variables,
        "parent_table": parent_table,
        "mechanism_table": mechanism_table,
        "performance": performance,
        "prediction_details": prediction_details,
        "noise_summary": noise_summary,
        "artifacts": artifacts,
    }


def resolve_scm_graph_path(config: dict[str, Any], project_root: Path, graph_path: str | Path | None = None) -> Path:
    """解析 Phase II 使用的图路径。优先级：命令行 > scm.graph_path > graph.path。"""
    if graph_path:
        return resolve_project_path(graph_path, project_root)
    scm_graph = config.get("scm", {}).get("graph_path")
    if scm_graph:
        candidate = resolve_project_path(scm_graph, project_root)
        if candidate.exists():
            return candidate
    return resolve_project_path(config["graph"]["path"], project_root)


def graph_variables_from_nodes(graph) -> list[str]:
    """从 DAG 节点导出需要读取的过程变量。"""
    return [str(node) for node in graph.nodes]


def optional_int(value: Any) -> int | None:
    """解析可选整数配置。"""
    if value in {None, ""}:
        return None
    return int(value)


def collect_prediction_details(
    scm: StructuralCausalModel,
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """收集预测明细，并可按总行数做确定性抽样。

    51 变量 SCM 会产生数百万行预测明细。采样只影响调试 CSV 和残差图，
    不影响机制性能或噪声摘要。
    """
    if not scm.mechanisms:
        return pd.DataFrame()
    frames = []
    per_table_limit = None
    if max_rows is not None and max_rows > 0:
        per_table_limit = max(max_rows // max(2 * len(scm.mechanisms), 1), 1)
    for split, df in [("train", train_df), ("calibration", calibration_df)]:
        for mechanism in scm.mechanisms.values():
            frame = mechanism.prediction_frame(df)
            if frame.empty:
                continue
            if per_table_limit is not None and len(frame) > per_table_limit:
                step = max(len(frame) // per_table_limit, 1)
                frame = frame.iloc[::step].head(per_table_limit).reset_index(drop=True)
            frames.append(frame.assign(split=split))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize_scm_noise(
    scm: StructuralCausalModel,
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
) -> pd.DataFrame:
    """不保留全量预测明细，直接汇总各机制的残差噪声。"""
    rows = []
    for split, df in [("train", train_df), ("calibration", calibration_df)]:
        for mechanism in scm.mechanisms.values():
            frame = mechanism.prediction_frame(df)
            residual = pd.to_numeric(frame.get("residual", pd.Series(dtype=float)), errors="coerce").dropna()
            normalized = pd.to_numeric(frame.get("normalized_residual", pd.Series(dtype=float)), errors="coerce").dropna()
            rows.append(
                {
                    "split": split,
                    "node": mechanism.node,
                    "noise_model": "empirical_absolute_residual",
                    "n_samples": len(residual),
                    "residual_mean": float(residual.mean()) if len(residual) else 0.0,
                    "residual_std": float(residual.std(ddof=0)) if len(residual) else 0.0,
                    "residual_q50": float(residual.quantile(0.50)) if len(residual) else 0.0,
                    "residual_q95": float(residual.quantile(0.95)) if len(residual) else 0.0,
                    "residual_q995": float(residual.quantile(0.995)) if len(residual) else 0.0,
                    "normalized_q95": float(normalized.quantile(0.95)) if len(normalized) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def write_scm_artifacts(
    config: dict[str, Any],
    project_root: Path,
    scm: StructuralCausalModel,
    graph,
    graph_path: Path,
    output_path: str | Path | None,
    parent_table: pd.DataFrame,
    mechanism_table: pd.DataFrame,
    performance: pd.DataFrame,
    prediction_details: pd.DataFrame,
    noise_summary: pd.DataFrame,
    source: str,
) -> dict[str, Path]:
    """保存 Phase II 的模型、表格、文本报告和图表。"""
    outputs = config.get("outputs", {})
    model_dir = resolve_project_path(outputs.get("model_dir", "outputs/models"), project_root)
    report_dir = resolve_project_path(outputs.get("report_dir", "outputs/reports"), project_root)
    figure_dir = resolve_project_path(outputs.get("figure_dir", "outputs/figures"), project_root)
    for path in [model_dir, report_dir, figure_dir]:
        path.mkdir(parents=True, exist_ok=True)

    model_path = resolve_project_path(output_path, project_root) if output_path else model_dir / "stage1_scm.joblib"
    prefix = str(config.get("scm", {}).get("output_prefix", "stage1_scm"))
    paths = {
        "model": model_path,
        "parents": report_dir / f"{prefix}_parents.csv",
        "mechanisms": report_dir / f"{prefix}_mechanisms.csv",
        "performance": report_dir / f"{prefix}_performance.csv",
        "prediction_details": report_dir / f"{prefix}_prediction_details.csv",
        "noise_summary": report_dir / f"{prefix}_noise_summary.csv",
        "equations": report_dir / f"{prefix}_equations.txt",
        "report": report_dir / f"{prefix}_report.txt",
        "graph_plot": figure_dir / f"{prefix}_graph.png",
        "performance_plot": figure_dir / f"{prefix}_mechanism_performance.png",
        "residual_plot": figure_dir / f"{prefix}_residual_distributions.png",
    }
    joblib.dump({"scm": scm, "graph_path": str(graph_path), "config": config}, model_path)
    parent_table.to_csv(paths["parents"], index=False)
    mechanism_table.to_csv(paths["mechanisms"], index=False)
    performance.to_csv(paths["performance"], index=False)
    prediction_details.to_csv(paths["prediction_details"], index=False)
    noise_summary.to_csv(paths["noise_summary"], index=False)
    paths["equations"].write_text(format_equations(mechanism_table), encoding="utf-8")
    paths["report"].write_text(format_scm_report(source, graph_path, parent_table, mechanism_table, performance, noise_summary), encoding="utf-8")
    save_graph_plot(graph, paths["graph_plot"])
    save_mechanism_performance_plot(performance, paths["performance_plot"])
    save_residual_distribution_plot(prediction_details, paths["residual_plot"])
    return paths


def summarize_noise_models(prediction_details: pd.DataFrame) -> pd.DataFrame:
    """用机制残差估计每个结构方程的噪声分布摘要。"""
    rows = []
    for (split, node), group in prediction_details.groupby(["split", "node"]):
        residual = pd.to_numeric(group["residual"], errors="coerce").dropna()
        normalized = pd.to_numeric(group["normalized_residual"], errors="coerce").dropna()
        rows.append(
            {
                "split": split,
                "node": node,
                "noise_model": "empirical_absolute_residual",
                "n_samples": len(residual),
                "residual_mean": float(residual.mean()) if len(residual) else 0.0,
                "residual_std": float(residual.std(ddof=0)) if len(residual) else 0.0,
                "residual_q50": float(residual.quantile(0.50)) if len(residual) else 0.0,
                "residual_q95": float(residual.quantile(0.95)) if len(residual) else 0.0,
                "residual_q995": float(residual.quantile(0.995)) if len(residual) else 0.0,
                "normalized_q95": float(normalized.quantile(0.95)) if len(normalized) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def format_equations(mechanism_table: pd.DataFrame) -> str:
    """导出结构方程文本。"""
    lines = ["Structural equations"]
    for row in mechanism_table.itertuples(index=False):
        lines.append(f"- {row.equation}")
    return "\n".join(lines) + "\n"


def format_scm_report(
    source: str,
    graph_path: Path,
    parent_table: pd.DataFrame,
    mechanism_table: pd.DataFrame,
    performance: pd.DataFrame,
    noise_summary: pd.DataFrame,
) -> str:
    """生成 Phase II 文本报告。"""
    lines = [
        "Phase II: SCM Estimation Report",
        f"data_source: {source}",
        f"graph_path: {graph_path}",
        f"nodes: {len(parent_table)}",
        f"mechanisms: {len(mechanism_table)}",
        "",
        "Mechanisms:",
    ]
    for row in mechanism_table.itertuples(index=False):
        lines.append(
            f"- {row.node}: task={row.task}, parents=[{row.parents}], "
            f"features={row.n_features}, residual_scale={row.residual_scale:.6f}"
        )
    lines.append("")
    lines.append("Calibration performance:")
    calibration = performance.loc[performance["split"].eq("calibration")]
    for row in calibration.itertuples(index=False):
        if getattr(row, "task") == "classification":
            lines.append(f"- {row.node}: accuracy={getattr(row, 'accuracy', float('nan')):.6f}, error_rate={getattr(row, 'error_rate', float('nan')):.6f}")
        else:
            lines.append(f"- {row.node}: r2={getattr(row, 'r2', float('nan')):.6f}, mae={getattr(row, 'mae', float('nan')):.6f}, rmse={getattr(row, 'rmse', float('nan')):.6f}")
    lines.append("")
    lines.append("Calibration noise summary:")
    calibration_noise = noise_summary.loc[noise_summary["split"].eq("calibration")]
    for row in calibration_noise.itertuples(index=False):
        lines.append(
            f"- {row.node}: residual_mean={row.residual_mean:.6f}, "
            f"residual_std={row.residual_std:.6f}, residual_q95={row.residual_q95:.6f}"
        )
    return "\n".join(lines) + "\n"

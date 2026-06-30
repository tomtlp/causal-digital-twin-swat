"""baseline 输入/输出可视化工具。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_input_signal_overview(
    attack_df: pd.DataFrame,
    variables: list[str],
    timestamp_column: str,
    label_column: str,
    output_path: str | Path,
    max_points: int = 2500,
) -> None:
    """绘制攻击窗口内各输入信号走势，并突出真实攻击点。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 图表只用于人眼检查，点数过多时均匀下采样，避免图像过密和保存过慢。
    data = downsample_for_plot(attack_df, max_points=max_points)
    x = data[timestamp_column] if timestamp_column in data.columns else data.index
    is_attack = data[label_column].astype(str).eq("Attack") if label_column in data.columns else pd.Series(False, index=data.index)

    fig, axes = plt.subplots(len(variables), 1, figsize=(13, 2.2 * len(variables)), sharex=True)
    if len(variables) == 1:
        axes = [axes]
    for axis, variable in zip(axes, variables):
        if variable not in data.columns:
            continue
        axis.plot(x, data[variable], linewidth=1.2, label=variable)
        if is_attack.any():
            axis.scatter(x[is_attack], data.loc[is_attack, variable], s=9, color="orange", label="Attack")
        axis.set_ylabel(variable)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("time")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle("Stage 1 input signals in evaluation window")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_input_distribution_plot(
    normal_df: pd.DataFrame,
    attack_df: pd.DataFrame,
    variables: list[str],
    label_column: str,
    output_path: str | Path,
) -> None:
    """对比 normal baseline 和攻击窗口中各变量的分布。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = 2
    n_rows = (len(variables) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.2 * n_rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    attack_mask = attack_df[label_column].astype(str).eq("Attack") if label_column in attack_df.columns else pd.Series(False, index=attack_df.index)
    for axis, variable in zip(axes, variables):
        normal = pd.to_numeric(normal_df[variable], errors="coerce").dropna() if variable in normal_df.columns else pd.Series(dtype=float)
        attack = pd.to_numeric(attack_df.loc[attack_mask, variable], errors="coerce").dropna() if variable in attack_df.columns else pd.Series(dtype=float)
        if not normal.empty:
            axis.hist(normal, bins=40, alpha=0.55, density=True, label="Normal train")
        if not attack.empty:
            axis.hist(attack, bins=40, alpha=0.55, density=True, label="Attack window")
        axis.set_title(variable)
        axis.grid(alpha=0.2)
    for axis in axes[len(variables) :]:
        axis.axis("off")
    axes[0].legend()
    fig.suptitle("Input distribution comparison")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_prediction_overlay(
    predictions: pd.DataFrame,
    timestamp_column: str,
    output_path: str | Path,
    max_points: int = 2500,
) -> None:
    """绘制 LIT101 观测值、预测值和残差，检查数字孪生是否偏离。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = downsample_for_plot(predictions, max_points=max_points)
    x = data[timestamp_column] if timestamp_column in data.columns else data.index
    true_attack = data["true_attack"].astype(bool) if "true_attack" in data.columns else pd.Series(False, index=data.index)
    is_anomaly = data["is_anomaly"].astype(bool) if "is_anomaly" in data.columns else pd.Series(False, index=data.index)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, height_ratios=[2, 1])
    top.plot(x, data["y_true"], label="Observed LIT101", linewidth=1.3)
    top.plot(x, data["y_pred"], label="Digital twin prediction", linewidth=1.2)
    if true_attack.any():
        top.scatter(x[true_attack], data.loc[true_attack, "y_true"], s=10, color="orange", label="True attack")
    top.set_ylabel("LIT101")
    top.grid(alpha=0.25)
    top.legend()

    bottom.plot(x, data["residual"], color="tab:blue", label="Residual", linewidth=1.2)
    if is_anomaly.any():
        bottom.scatter(x[is_anomaly], data.loc[is_anomaly, "residual"], s=10, color="black", label="Detected")
    bottom.set_ylabel("Residual")
    bottom.set_xlabel("time")
    bottom.grid(alpha=0.25)
    bottom.legend()
    fig.suptitle("LIT101 prediction and residual output")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_event_timeline(events: pd.DataFrame, output_path: str | Path) -> None:
    """绘制检测到的异常事件及其最大残差。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 3.8))
    if events.empty:
        axis.text(0.5, 0.5, "No detected events", ha="center", va="center")
        axis.axis("off")
    else:
        labels = [f"Event {int(row.event_id)}" for row in events.itertuples(index=False)]
        values = events["max_residual"].astype(float)
        axis.barh(labels, values, color="#4c78a8")
        axis.set_xlabel("max residual")
        axis.set_title("Detected anomaly events")
        axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_root_cause_bar(root_cause_scores: pd.DataFrame, output_path: str | Path) -> None:
    """绘制根因候选变量得分条形图。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 4.2))
    if root_cause_scores.empty:
        axis.text(0.5, 0.5, "No root-cause scores", ha="center", va="center")
        axis.axis("off")
    else:
        data = root_cause_scores.sort_values("score", ascending=True)
        axis.barh(data["variable"], data["score"], color="#59a14f")
        axis.set_xlabel("score")
        axis.set_title("Root-cause ranking")
        axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def downsample_for_plot(df: pd.DataFrame, max_points: int = 2500) -> pd.DataFrame:
    """对长时间序列做均匀下采样，保证图表可读。"""
    if len(df) <= max_points:
        return df.copy()
    step = max(1, len(df) // max_points)
    return df.iloc[::step].copy()

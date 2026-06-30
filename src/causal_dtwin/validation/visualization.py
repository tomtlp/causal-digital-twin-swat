"""Phase III 验证图表。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_temporal_cv_plot(cv_results: pd.DataFrame, output_path: str | Path) -> None:
    """绘制 temporal CV 中各机制的 R2 / accuracy 走势。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validation = cv_results.loc[cv_results["split"].eq("calibration")].copy()
    if "r2" not in validation.columns:
        validation["r2"] = pd.NA
    if "accuracy" not in validation.columns:
        validation["accuracy"] = pd.NA

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    regression = validation.loc[validation["task"].eq("regression") & validation["r2"].notna()]
    classification = validation.loc[validation["task"].eq("classification") & validation["accuracy"].notna()]

    if regression.empty:
        axes[0].text(0.5, 0.5, "No regression CV metrics", ha="center", va="center")
        axes[0].axis("off")
    else:
        for node, group in regression.groupby("node"):
            axes[0].plot(group["fold"], group["r2"], marker="o", label=node)
        axes[0].set_title("Temporal CV regression R2")
        axes[0].set_xlabel("fold")
        axes[0].set_ylabel("R2")
        axes[0].grid(alpha=0.25)
        axes[0].legend()

    if classification.empty:
        axes[1].text(0.5, 0.5, "No classification CV metrics", ha="center", va="center")
        axes[1].axis("off")
    else:
        for node, group in classification.groupby("node"):
            axes[1].plot(group["fold"], group["accuracy"], marker="o", label=node)
        axes[1].set_title("Temporal CV classification accuracy")
        axes[1].set_xlabel("fold")
        axes[1].set_ylabel("accuracy")
        axes[1].set_ylim(0, 1.05)
        axes[1].grid(alpha=0.25)
        axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_natural_experiment_plot(scores: pd.DataFrame, threshold: float, output_path: str | Path) -> None:
    """绘制自然实验窗口里的 MCAI、阈值、真实攻击标签和检测结果。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = scores["Timestamp"] if "Timestamp" in scores.columns else scores.index
    true_attack = scores["true_attack"].astype(bool) if "true_attack" in scores.columns else pd.Series(False, index=scores.index)
    is_anomaly = scores["is_anomaly"].astype(bool) if "is_anomaly" in scores.columns else pd.Series(False, index=scores.index)

    fig, axis = plt.subplots(figsize=(13, 4.5))
    axis.plot(x, scores["mcai"], label="MCAI(t)", linewidth=1.2)
    axis.axhline(threshold, color="red", linestyle="--", label="threshold")
    if true_attack.any():
        axis.scatter(x[true_attack], scores.loc[true_attack, "mcai"], s=9, color="orange", label="true attack")
    if is_anomaly.any():
        axis.scatter(x[is_anomaly], scores.loc[is_anomaly, "mcai"], s=8, color="black", label="detected")
    axis.set_title("Natural experiment validation: attack-window MCAI")
    axis.set_ylabel("MCAI")
    axis.set_xlabel("time")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

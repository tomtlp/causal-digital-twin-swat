"""Phase II SCM 可视化。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_mechanism_performance_plot(performance: pd.DataFrame, output_path: str | Path) -> None:
    """绘制每个机制在 calibration 集上的主要性能指标。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    calib = performance.loc[performance["split"].eq("calibration")].copy()
    if "r2" not in calib.columns:
        calib["r2"] = pd.NA
    if "accuracy" not in calib.columns:
        calib["accuracy"] = pd.NA
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    regression = calib.loc[calib["task"].eq("regression") & calib["r2"].notna()]
    classification = calib.loc[calib["task"].eq("classification") & calib["accuracy"].notna()]
    if regression.empty:
        axes[0].text(0.5, 0.5, "No regression mechanisms", ha="center", va="center")
        axes[0].axis("off")
    else:
        axes[0].bar(regression["node"], regression["r2"], color="#4c78a8")
        axes[0].set_ylim(min(-0.1, float(regression["r2"].min()) - 0.05), 1.05)
        axes[0].set_title("Regression mechanisms: R2")
        axes[0].grid(axis="y", alpha=0.25)
    if classification.empty:
        axes[1].text(0.5, 0.5, "No classification mechanisms", ha="center", va="center")
        axes[1].axis("off")
    else:
        axes[1].bar(classification["node"], classification["accuracy"], color="#59a14f")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Classification mechanisms: accuracy")
        axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("SCM mechanism validation on calibration data")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_residual_distribution_plot(predictions: pd.DataFrame, output_path: str | Path) -> None:
    """绘制各结构机制 calibration residual 分布。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if predictions.empty or "split" not in predictions.columns or "node" not in predictions.columns:
        calib = pd.DataFrame()
    else:
        calib = predictions.loc[predictions["split"].eq("calibration")].copy()
    all_nodes = list(calib["node"].drop_duplicates())
    max_nodes = 20
    nodes = all_nodes[:max_nodes]
    if not nodes:
        fig, axis = plt.subplots(figsize=(8, 3))
        axis.text(0.5, 0.5, "No residuals", ha="center", va="center")
        axis.axis("off")
    else:
        fig, axes = plt.subplots(len(nodes), 1, figsize=(10, max(3, 2.4 * len(nodes))))
        if len(nodes) == 1:
            axes = [axes]
        for axis, node in zip(axes, nodes):
            values = calib.loc[calib["node"].eq(node), "normalized_residual"].dropna()
            axis.hist(values, bins=40, color="#f28e2b", alpha=0.75)
            axis.set_title(f"{node} normalized residual")
            axis.grid(axis="y", alpha=0.25)
        if len(all_nodes) > max_nodes:
            fig.suptitle(f"SCM residual distributions (showing {max_nodes} of {len(all_nodes)} mechanisms)")
        fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

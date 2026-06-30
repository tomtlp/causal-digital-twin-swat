"""Phase IV 因果监控可视化。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_mcai_stream_plot(scores: pd.DataFrame, threshold: float, output_path: str | Path) -> None:
    """绘制攻击窗口中的 MCAI(t)、阈值、真实攻击标签和检测点。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = scores["Timestamp"] if "Timestamp" in scores.columns else scores.index
    true_attack = scores["true_attack"].astype(bool) if "true_attack" in scores.columns else pd.Series(False, index=scores.index)
    is_anomaly = scores["is_anomaly"].astype(bool) if "is_anomaly" in scores.columns else pd.Series(False, index=scores.index)

    fig, axis = plt.subplots(figsize=(13, 4.5))
    axis.plot(x, scores["mcai"], linewidth=1.2, label="MCAI(t)")
    axis.axhline(threshold, color="red", linestyle="--", label="threshold")
    if true_attack.any():
        axis.scatter(x[true_attack], scores.loc[true_attack, "mcai"], s=9, color="orange", label="true attack")
    if is_anomaly.any():
        axis.scatter(x[is_anomaly], scores.loc[is_anomaly, "mcai"], s=8, color="black", label="detected")
    axis.set_title("Phase IV causal monitoring")
    axis.set_xlabel("time")
    axis.set_ylabel("MCAI")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_root_cause_plot(root_causes: pd.DataFrame, output_path: str | Path, top_k: int = 8) -> None:
    """绘制根因候选的综合分数柱状图。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = root_causes.head(top_k).sort_values("score", ascending=True)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    if frame.empty:
        axis.text(0.5, 0.5, "No root-cause scores", ha="center", va="center")
        axis.axis("off")
    else:
        axis.barh(frame["variable"], frame["score"], color="#4472C4")
        axis.set_title("Root cause ranking")
        axis.set_xlabel("score")
        axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

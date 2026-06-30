"""残差和检测结果绘图辅助函数。"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_residual_plot(
    residuals: pd.Series,
    threshold: float,
    output_path: str | Path,
    is_anomaly: pd.Series | None = None,
    true_attack: pd.Series | None = None,
) -> None:
    """保存带阈值线的残差时间序列图。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 4))
    residuals.plot(label="Residual")
    plt.axhline(threshold, color="red", linestyle="--", label="Threshold")
    if true_attack is not None and true_attack.any():
        attack_positions = true_attack[true_attack.astype(bool)].index
        plt.scatter(attack_positions, residuals.loc[attack_positions], s=8, color="orange", label="True attack")
    if is_anomaly is not None and is_anomaly.any():
        detected_positions = is_anomaly[is_anomaly.astype(bool)].index
        plt.scatter(detected_positions, residuals.loc[detected_positions], s=6, color="black", label="Detected")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

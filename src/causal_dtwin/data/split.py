"""数据集切分辅助函数。"""

import pandas as pd


def split_by_label(
    df: pd.DataFrame,
    label_column: str,
    normal_value: str = "Normal",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按标签把数据切分成 normal 和 attack 两部分。"""
    if label_column not in df.columns:
        raise KeyError(f"Missing label column: {label_column}")
    is_normal = df[label_column].astype(str).str.strip().eq(normal_value)
    return df.loc[is_normal].copy(), df.loc[~is_normal].copy()


def sequential_train_calibration_split(
    normal_df: pd.DataFrame,
    train_fraction: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按时间顺序把 normal 数据切分为训练集和校准集。"""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if len(normal_df) < 3:
        raise ValueError("Need at least three normal rows for train/calibration split")
    split_at = max(1, min(len(normal_df) - 1, int(len(normal_df) * train_fraction)))
    train = normal_df.iloc[:split_at].copy()
    calibration = normal_df.iloc[split_at:].copy()
    return train, calibration

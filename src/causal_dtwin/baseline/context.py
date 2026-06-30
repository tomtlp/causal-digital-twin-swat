"""LIT101 baseline 各阶段共享的数据结构。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd


@dataclass
class Lit101BaselineContext:
    """贯穿整个 baseline 的上下文。

    这个对象避免在训练、检测、根因和输出阶段反复传一长串参数。
    normal_train 用于训练模型，normal_calibration 用于估计正常残差阈值。
    """

    config: dict
    project_root: Path
    random_seed: int
    source: str
    graph: nx.DiGraph
    target: str
    variables: list[str]
    feature_columns: list[str]
    metadata_columns: list[str]
    normal_df: pd.DataFrame
    attack_df: pd.DataFrame
    normal_train: pd.DataFrame
    normal_calibration: pd.DataFrame


@dataclass
class TwinTrainingResult:
    """数字孪生训练阶段产物。"""

    twin: object
    calibration_residuals: pd.Series
    feature_columns: list[str]


@dataclass
class DetectionResult:
    """残差异常检测阶段产物。"""

    detector: object
    predictions: pd.DataFrame
    events: pd.DataFrame
    metrics: dict[str, float]

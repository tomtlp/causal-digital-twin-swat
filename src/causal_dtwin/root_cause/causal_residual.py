"""基于因果机制残差的根因定位评分。"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from causal_dtwin.twin.sklearn_models import make_regressor


def score_by_residual_shift(
    baseline: pd.DataFrame,
    attack: pd.DataFrame,
    candidates: list[str],
) -> pd.Series:
    """用正常基线和攻击窗口之间的均值绝对漂移为候选根因打分。"""
    scores = {}
    for column in candidates:
        if column not in baseline.columns or column not in attack.columns:
            continue
        scores[column] = float(abs(attack[column].mean() - baseline[column].mean()))
    return pd.Series(scores).sort_values(ascending=False)


@dataclass
class CausalResidualRootCauseScorer:
    """使用局部因果机制残差对候选变量排序。"""

    graph: nx.DiGraph
    target: str
    candidates: list[str]
    input_window: int = 5
    model_type: str = "ridge"
    random_state: int = 42
    mechanism_score_weight: float = 1.5
    value_shift_score_weight: float = 0.35
    source_value_weight: float = 0.35
    target_prior_weight: float = 1.25
    baseline_: dict[str, tuple[float, float]] = field(default_factory=dict)
    mechanisms_: dict[str, dict] = field(default_factory=dict)

    def fit(self, normal_df: pd.DataFrame) -> "CausalResidualRootCauseScorer":
        """在 normal 数据上拟合局部机制和变量基线分布。"""
        for candidate in self.candidates:
            if candidate not in normal_df.columns:
                continue
            values = pd.to_numeric(normal_df[candidate], errors="coerce").dropna()
            self.baseline_[candidate] = (
                float(values.median()),
                _robust_scale(values),
            )

            parents = [node for node in self.graph.predecessors(candidate) if node in normal_df.columns]
            if not parents:
                continue
            x_train, y_train = _make_mechanism_frame(
                normal_df,
                node=candidate,
                parents=parents,
                input_window=self.input_window,
            )
            if len(x_train) < 20:
                continue
            estimator = make_regressor(self.model_type, random_state=self.random_state)
            estimator.fit(x_train, y_train)
            residuals = (y_train - estimator.predict(x_train)).abs()
            self.mechanisms_[candidate] = {
                "parents": parents,
                "feature_columns": list(x_train.columns),
                "estimator": estimator,
                "scale": max(float(residuals.quantile(0.995)), _robust_scale(residuals), 1e-9),
            }
        return self

    def score(self, event_df: pd.DataFrame) -> pd.DataFrame:
        """对一个已检测异常事件窗口中的候选根因打分。"""
        if event_df.empty:
            raise ValueError("Cannot score an empty event window.")

        rows = []
        for candidate in self.candidates:
            if candidate not in event_df.columns or candidate not in self.baseline_:
                continue
            baseline_median, baseline_scale = self.baseline_[candidate]
            event_values = pd.to_numeric(event_df[candidate], errors="coerce").dropna()
            if event_values.empty:
                continue

            value_shift_score = abs(float(event_values.median()) - baseline_median) / baseline_scale
            mechanism_score = 0.0
            mechanism = self.mechanisms_.get(candidate)
            if mechanism is not None:
                x_event, y_event = _make_mechanism_frame(
                    event_df,
                    node=candidate,
                    parents=mechanism["parents"],
                    input_window=self.input_window,
                )
                if not x_event.empty:
                    x_event = x_event.reindex(columns=mechanism["feature_columns"])
                    residuals = (y_event - mechanism["estimator"].predict(x_event)).abs()
                    mechanism_score = float(residuals.median()) / mechanism["scale"]

            graph_distance, graph_weight = _graph_weight(self.graph, candidate, self.target)
            if mechanism is None:
                base_score = self.source_value_weight * value_shift_score
            else:
                base_score = (
                    self.mechanism_score_weight * mechanism_score
                    + self.value_shift_score_weight * value_shift_score
                )
            if candidate == self.target:
                base_score *= self.target_prior_weight
            rows.append(
                {
                    "variable": candidate,
                    "score": base_score * graph_weight,
                    "mechanism_score": mechanism_score,
                    "value_shift_score": value_shift_score,
                    "graph_distance_to_target": graph_distance,
                    "graph_weight": graph_weight,
                }
            )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "variable",
                    "score",
                    "mechanism_score",
                    "value_shift_score",
                    "graph_distance_to_target",
                    "graph_weight",
                ]
            )
        return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def _make_mechanism_frame(
    df: pd.DataFrame,
    node: str,
    parents: list[str],
    input_window: int,
) -> tuple[pd.DataFrame, pd.Series]:
    feature_data: dict[str, pd.Series] = {}
    for parent in parents:
        for lag in range(input_window):
            feature_data[f"{parent}_lag{lag}"] = df[parent].shift(lag)
    for lag in range(1, input_window + 1):
        feature_data[f"{node}_lag{lag}"] = df[node].shift(lag)
    x = pd.DataFrame(feature_data, index=df.index)
    y = df[node].rename(node)
    frame = pd.concat([x, y], axis=1).dropna()
    return frame.loc[:, x.columns], frame[node]


def _robust_scale(values: pd.Series) -> float:
    median = float(values.median())
    mad = float(np.median(np.abs(values - median)))
    std = float(values.std(ddof=0)) if len(values) > 1 else 0.0
    return max(1.4826 * mad, std, 1e-9)


def _graph_weight(graph: nx.DiGraph, candidate: str, target: str) -> tuple[float, float]:
    if candidate == target:
        return 0.0, 1.15
    if candidate in graph and target in graph and nx.has_path(graph, candidate, target):
        distance = float(nx.shortest_path_length(graph, candidate, target))
        return distance, 1.0 / (1.0 + 0.25 * distance)
    if candidate in graph and target in graph and nx.has_path(graph, target, candidate):
        distance = float(nx.shortest_path_length(graph, target, candidate))
        return -distance, 0.6 / (1.0 + distance)
    return float("inf"), 0.4

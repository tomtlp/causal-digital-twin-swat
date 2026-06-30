"""SCM 节点机制使用的估计器工厂。"""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from causal_dtwin.twin.sklearn_models import make_regressor


def is_actuator_like(series: pd.Series) -> bool:
    """判断一个变量是否足够离散，适合按执行器/分类机制建模。"""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return False
    return values.nunique() <= 8 and values.nunique() / len(values) < 0.05


def make_node_estimator(
    y: pd.Series,
    continuous_model: str = "random_forest",
    actuator_model: str = "logistic",
    random_state: int = 42,
):
    """根据节点数据类型创建估计器，并返回对应任务类型。"""
    if is_actuator_like(y):
        if pd.to_numeric(y, errors="coerce").dropna().nunique() < 2:
            return DummyClassifier(strategy="most_frequent"), "classification"
        if actuator_model == "random_forest":
            return (
                RandomForestClassifier(n_estimators=120, min_samples_leaf=2, random_state=random_state, n_jobs=-1),
                "classification",
            )
        return (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=random_state)),
            "classification",
        )
    return make_regressor(continuous_model, random_state=random_state), "regression"

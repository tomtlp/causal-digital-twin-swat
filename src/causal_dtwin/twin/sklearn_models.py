"""基于 scikit-learn 的数字孪生模型。"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from causal_dtwin.twin.base import DigitalTwinModel


class SklearnRegressorTwin(DigitalTwinModel):
    """把 scikit-learn 回归器包装成项目统一模型接口。"""

    def __init__(self, estimator=None) -> None:
        if estimator is None:
            estimator = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            )
        self.estimator = estimator

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "SklearnRegressorTwin":
        self.estimator.fit(x, y)
        return self

    def predict(self, x: pd.DataFrame) -> pd.Series:
        values = self.estimator.predict(x)
        return pd.Series(values, index=x.index, name="prediction")

    def save(self, path: str | Path) -> None:
        """持久化内部估计器。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, path)

    @classmethod
    def load(cls, path: str | Path) -> "SklearnRegressorTwin":
        """加载已经持久化的估计器。"""
        return cls(estimator=joblib.load(path))


def make_regressor(
    model_type: str,
    random_state: int = 42,
    params: dict | None = None,
):
    """创建项目支持的 scikit-learn 回归器。"""
    params = params or {}
    model_type = model_type.lower()
    if model_type in {"random_forest", "rf"}:
        defaults = {
            "n_estimators": 160,
            "max_depth": 18,
            "min_samples_leaf": 2,
            "random_state": random_state,
            "n_jobs": -1,
        }
        defaults.update(params)
        return RandomForestRegressor(**defaults)
    if model_type in {"extra_trees", "et"}:
        defaults = {
            "n_estimators": 160,
            "max_depth": 18,
            "min_samples_leaf": 2,
            "random_state": random_state,
            "n_jobs": -1,
        }
        defaults.update(params)
        return ExtraTreesRegressor(**defaults)
    if model_type == "ridge":
        defaults = {"alpha": 1.0}
        defaults.update(params)
        return make_pipeline(StandardScaler(), Ridge(**defaults))
    if model_type in {"linear", "linear_regression"}:
        return make_pipeline(StandardScaler(), LinearRegression())
    raise ValueError(f"Unsupported model type: {model_type}")

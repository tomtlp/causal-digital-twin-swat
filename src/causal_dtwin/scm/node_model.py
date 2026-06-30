"""局部结构机制模型。

每个 NodeMechanism 对应 SCM 中一条结构方程：

    V_i(t) = f_i(PA_i(t-k), V_i(t-k)) + epsilon_i

其中 PA_i 来自 DAG 的父节点，V_i 自身滞后项用于控制时间序列自相关。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier


@dataclass
class NodeMechanism:
    """单个节点的结构机制模型。"""

    node: str
    parents: list[str]
    estimator: object
    task: str
    input_window: int = 5
    feature_columns_: list[str] = field(default_factory=list)
    scale_: float = 1.0
    n_train_samples_: int = 0

    def make_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """构造该节点的滞后机制学习表。"""
        data = {}
        for parent in self.parents:
            if parent not in df.columns:
                continue
            for lag in range(self.input_window):
                data[f"{parent}_lag{lag}"] = df[parent].shift(lag)
        for lag in range(1, self.input_window + 1):
            data[f"{self.node}_lag{lag}"] = df[self.node].shift(lag)
        x = pd.DataFrame(data, index=df.index)
        y = df[self.node]
        frame = pd.concat([x, y], axis=1).dropna()
        return frame.loc[:, x.columns], frame[self.node]

    def fit(self, df: pd.DataFrame) -> "NodeMechanism":
        """拟合结构机制，并估计正常残差尺度。"""
        x, y = self.make_frame(df)
        if self.task == "classification" and pd.Series(y).nunique(dropna=True) < 2:
            self.estimator = DummyClassifier(strategy="most_frequent")
        self.estimator.fit(x, y)
        self.feature_columns_ = list(x.columns)
        self.n_train_samples_ = len(x)
        residuals = self.residuals(df)
        self.scale_ = max(float(residuals.quantile(0.995)), float(residuals.std(ddof=0)), 1e-9)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """使用结构机制预测节点值。"""
        x, _ = self.make_frame(df)
        x = x.reindex(columns=self.feature_columns_)
        if x.empty:
            return pd.Series(dtype=float, index=x.index, name=f"{self.node}_pred")
        values = self.estimator.predict(x)
        return pd.Series(values, index=x.index, name=f"{self.node}_pred")

    def residuals(self, df: pd.DataFrame) -> pd.Series:
        """计算机制残差。分类任务中错误为 1，正确为 0。"""
        x, y = self.make_frame(df)
        if not self.feature_columns_:
            self.feature_columns_ = list(x.columns)
        x = x.reindex(columns=self.feature_columns_)
        if x.empty:
            return pd.Series(dtype=float, index=x.index, name=self.node)
        pred = pd.Series(self.estimator.predict(x), index=x.index)
        if self.task == "classification":
            return y.ne(pred).astype(float).rename(self.node)
        return (pd.to_numeric(y, errors="coerce") - pd.to_numeric(pred, errors="coerce")).abs().rename(self.node)

    def normalized_residuals(self, df: pd.DataFrame) -> pd.Series:
        """计算尺度归一化机制残差。"""
        return (self.residuals(df) / max(self.scale_, 1e-9)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def prediction_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """返回该节点的 y_true / y_pred / residual 明细表。"""
        x, y = self.make_frame(df)
        x = x.reindex(columns=self.feature_columns_)
        if x.empty:
            return pd.DataFrame(
                columns=["row_index", "node", "y_true", "y_pred", "residual", "normalized_residual"]
            )
        y_pred = pd.Series(self.estimator.predict(x), index=x.index, name="y_pred")
        if self.task == "classification":
            residual = y.ne(y_pred).astype(float)
        else:
            residual = (pd.to_numeric(y, errors="coerce") - pd.to_numeric(y_pred, errors="coerce")).abs()
        return pd.DataFrame(
            {
                "row_index": x.index,
                "node": self.node,
                "y_true": y,
                "y_pred": y_pred,
                "residual": residual,
                "normalized_residual": residual / max(self.scale_, 1e-9),
            }
        )

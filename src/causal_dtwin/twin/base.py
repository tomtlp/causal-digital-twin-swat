"""数字孪生预测模型的基础接口。"""

from abc import ABC, abstractmethod

import pandas as pd


class DigitalTwinModel(ABC):
    """所有数字孪生预测器共享的最小接口。"""

    @abstractmethod
    def fit(self, x: pd.DataFrame, y: pd.Series) -> "DigitalTwinModel":
        """拟合模型。"""

    @abstractmethod
    def predict(self, x: pd.DataFrame) -> pd.Series:
        """预测目标变量。"""

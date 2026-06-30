"""面向 LIT101 的简化物理启发模型。"""

import pandas as pd

from causal_dtwin.twin.base import DigitalTwinModel


class Lit101PhysicsTwin(DigitalTwinModel):
    """质量守恒启发的 LIT101 模型占位实现。"""

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "Lit101PhysicsTwin":
        self.baseline_ = float(y.mean())
        return self

    def predict(self, x: pd.DataFrame) -> pd.Series:
        return pd.Series(self.baseline_, index=x.index, name="LIT101_pred")

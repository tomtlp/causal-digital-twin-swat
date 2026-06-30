"""基于残差阈值的异常检测器。"""

from dataclasses import dataclass

import pandas as pd

from causal_dtwin.detection.threshold import estimate_threshold


def detect_by_threshold(residuals: pd.Series, threshold: float) -> pd.Series:
    """根据阈值返回逐点异常布尔序列。"""
    return residuals.gt(threshold).rename("is_anomaly")


@dataclass
class ResidualThresholdDetector:
    """从校准残差中拟合一个标量阈值，并用于异常判定。"""

    method: str = "quantile"
    quantile: float = 0.995
    threshold_scale: float = 1.0
    threshold_: float | None = None

    def fit(self, residuals: pd.Series) -> "ResidualThresholdDetector":
        """根据校准残差估计阈值。"""
        self.threshold_ = estimate_threshold(
            residuals=residuals,
            method=self.method,
            quantile=self.quantile,
            scale=self.threshold_scale,
        )
        return self

    def predict(self, residuals: pd.Series) -> pd.Series:
        """把残差序列判定为正常或异常。"""
        if self.threshold_ is None:
            raise RuntimeError("Detector must be fitted before predict().")
        return detect_by_threshold(residuals, threshold=self.threshold_)

"""在线风格的因果监控器。"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import pandas as pd

from causal_dtwin.monitoring.mcai import compute_mcai, fit_mcai_threshold


@dataclass
class OnlineCausalMonitor:
    """把训练好的 SCM 应用到数据流，并用 MCAI 阈值判定异常。"""

    scm: object
    threshold: float | None = None
    threshold_method: str = "quantile"
    quantile: float = 0.995
    aggregate: str = "max"
    graph: nx.DiGraph | None = None

    def fit_threshold(self, normal_df: pd.DataFrame) -> "OnlineCausalMonitor":
        """在正常数据上拟合 MCAI 阈值。"""
        residuals = self.scm.residual_table(normal_df)
        self.threshold = fit_mcai_threshold(
            compute_mcai(residuals, aggregate=self.aggregate, graph=self.graph or getattr(self.scm, "graph", None)),
            method=self.threshold_method,
            quantile=self.quantile,
        )
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """对一段数据打分，返回机制残差、MCAI 和异常标记。"""
        if self.threshold is None:
            raise RuntimeError("Monitor threshold is not fitted.")
        residuals = self.scm.residual_table(df)
        mcai = compute_mcai(residuals, aggregate=self.aggregate, graph=self.graph or getattr(self.scm, "graph", None))
        result = residuals.copy()
        result["mcai"] = mcai
        result["is_anomaly"] = mcai.gt(self.threshold)
        return result

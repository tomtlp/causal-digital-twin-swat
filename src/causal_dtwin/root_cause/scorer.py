"""根因定位评分器基础接口。"""

from abc import ABC, abstractmethod

import pandas as pd


class RootCauseScorer(ABC):
    """候选根因排序器接口。"""

    @abstractmethod
    def score(self, data: pd.DataFrame) -> pd.Series:
        """返回每个候选变量的根因分数。"""

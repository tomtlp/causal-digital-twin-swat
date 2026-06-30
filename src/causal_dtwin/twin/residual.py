"""异常检测使用的残差计算函数。"""

import pandas as pd


def signed_residual(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    """计算带符号预测残差。"""
    return (y_true - y_pred).rename("signed_residual")


def absolute_residual(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    """计算绝对预测残差。"""
    return (y_true - y_pred).abs().rename("residual")


def residual_frame(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """构造标准残差明细表。"""
    return pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "signed_residual": signed_residual(y_true, y_pred),
            "residual": absolute_residual(y_true, y_pred),
        }
    )

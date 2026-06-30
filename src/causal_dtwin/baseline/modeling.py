"""LIT101 baseline 的数字孪生建模阶段。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.baseline.context import Lit101BaselineContext, TwinTrainingResult
from causal_dtwin.data.preprocess import make_lagged_supervised_frame
from causal_dtwin.twin.residual import residual_frame
from causal_dtwin.twin.sklearn_models import SklearnRegressorTwin, make_regressor


def train_lit101_twin(context: Lit101BaselineContext) -> TwinTrainingResult:
    """训练 LIT101 数字孪生，并计算 calibration residual。

    训练集学习正常机制，校准集只用于估计正常残差分布，不参与模型拟合。
    """
    model_cfg = context.config.get("model", {})
    # x_train 是滞后展开后的输入变量，y_train 是未来一步 LIT101。
    x_train, y_train, _ = make_supervised(context, context.normal_train)
    x_calib, y_calib, _ = make_supervised(context, context.normal_calibration)
    if x_calib.empty:
        x_calib, y_calib = x_train, y_train

    model_type = str(model_cfg.get("type", "random_forest"))
    estimator = make_regressor(
        model_type,
        random_state=context.random_seed,
        params=model_cfg.get(model_type, {}),
    )
    twin = SklearnRegressorTwin(estimator=estimator).fit(x_train, y_train)
    # calibration residual 用来估计“正常情况下预测误差应有多大”。
    calibration_prediction = twin.predict(x_calib)
    calibration_residuals = residual_frame(y_calib, calibration_prediction)["residual"]
    return TwinTrainingResult(
        twin=twin,
        calibration_residuals=calibration_residuals,
        feature_columns=list(x_train.columns),
    )


def predict_attack_window(context: Lit101BaselineContext, training: TwinTrainingResult) -> pd.DataFrame:
    """在攻击窗口上预测 LIT101，并返回真实值、预测值和残差。"""
    x_attack, y_attack, attack_meta = make_supervised(context, context.attack_df)
    attack_prediction = training.twin.predict(x_attack)
    return pd.concat(
        [
            attack_meta.reset_index(drop=True),
            residual_frame(y_attack, attack_prediction).reset_index(drop=True),
        ],
        axis=1,
    )


def make_supervised(context: Lit101BaselineContext, df: pd.DataFrame):
    """按配置构造滞后监督学习样本。

    默认不包含 LIT101 自身历史，因为 LIT101 是攻击目标；
    若模型看到被篡改的 LIT101_lag，可能会跟随假信号，导致残差变小。
    """
    model_cfg = context.config.get("model", {})
    return make_lagged_supervised_frame(
        df,
        feature_columns=context.feature_columns,
        target_column=context.target,
        input_window=int(model_cfg.get("input_window", 10)),
        prediction_horizon=int(model_cfg.get("prediction_horizon", 1)),
        metadata_columns=context.metadata_columns,
        include_target_history=bool(model_cfg.get("include_target_history", False)),
    )

"""SWaT 时间序列预处理辅助函数。"""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """返回列名已去除前后空格的数据副本。"""
    result = df.copy()
    result.columns = [str(col).strip() for col in result.columns]
    return result


def resolve_column_name(df: pd.DataFrame, expected: str) -> str | None:
    """用精确匹配和大小写不敏感匹配解析列名。"""
    if expected in df.columns:
        return expected
    expected_key = expected.strip().lower()
    for column in df.columns:
        if str(column).strip().lower() == expected_key:
            return str(column)
    return None


def sort_by_timestamp(df: pd.DataFrame, timestamp_column: str) -> pd.DataFrame:
    """如果存在时间戳列，就按时间顺序排序。"""
    if timestamp_column not in df.columns:
        return df.copy()
    result = df.copy()
    result[timestamp_column] = parse_swat_timestamps(result[timestamp_column])
    return result.sort_values(timestamp_column).reset_index(drop=True)


def normalize_attack_labels(series: pd.Series) -> pd.Series:
    """把常见 SWaT 标签写法统一成 Normal / Attack。"""
    normalized = series.astype(str).str.strip()
    compact = normalized.str.replace(" ", "", regex=False).str.lower()
    return pd.Series(
        np.where(compact.isin({"attack", "attacks", "1", "true"}), "Attack", "Normal"),
        index=series.index,
        name=series.name,
    )


def parse_swat_timestamps(series: pd.Series) -> pd.Series:
    """解析 SWaT 时间戳，同时兼容合成数据的 ISO 时间格式。"""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(text.loc[missing], errors="coerce", dayfirst=True)
    return parsed


def ensure_label_column(
    df: pd.DataFrame,
    label_column: str,
    default_label: str = "Normal",
) -> pd.DataFrame:
    """确保存在归一化后的标签列。"""
    result = normalize_column_names(df)
    resolved = resolve_column_name(result, label_column)
    if resolved is None:
        result[label_column] = default_label
    elif resolved != label_column:
        result = result.rename(columns={resolved: label_column})
    result[label_column] = normalize_attack_labels(result[label_column])
    if default_label == "Attack" and resolved is None:
        result[label_column] = "Attack"
    return result


def coerce_numeric_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """把指定列转成数值，并填补短缺失段。"""
    result = df.copy()
    for column in columns:
        if column not in result.columns:
            continue
        result[column] = pd.to_numeric(result[column], errors="coerce")
    numeric_columns = [column for column in columns if column in result.columns]
    if numeric_columns:
        result[numeric_columns] = result[numeric_columns].ffill().bfill()
    return result


def clean_stage1_frame(
    df: pd.DataFrame,
    variables: list[str],
    timestamp_column: str,
    label_column: str,
    default_label: str = "Normal",
) -> pd.DataFrame:
    """清洗 SWaT 数据表，并只保留当前实验需要的变量。"""
    result = ensure_label_column(df, label_column=label_column, default_label=default_label)

    resolved_timestamp = resolve_column_name(result, timestamp_column)
    if resolved_timestamp is not None and resolved_timestamp != timestamp_column:
        result = result.rename(columns={resolved_timestamp: timestamp_column})
    if timestamp_column in result.columns:
        result[timestamp_column] = parse_swat_timestamps(result[timestamp_column])

    rename_map: dict[str, str] = {}
    for variable in variables:
        resolved = resolve_column_name(result, variable)
        if resolved is not None and resolved != variable:
            rename_map[resolved] = variable
    if rename_map:
        result = result.rename(columns=rename_map)

    missing = [variable for variable in variables if variable not in result.columns]
    if missing:
        raise KeyError(f"Missing required SWaT columns: {missing}")

    keep_columns = [column for column in [timestamp_column, label_column] if column in result.columns]
    keep_columns.extend(variables)
    result = result.loc[:, keep_columns].copy()
    result = coerce_numeric_columns(result, variables)
    result = result.dropna(subset=variables).reset_index(drop=True)
    if timestamp_column in result.columns:
        result = sort_by_timestamp(result, timestamp_column)
    return result


def make_lagged_supervised_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    input_window: int,
    prediction_horizon: int,
    metadata_columns: list[str] | None = None,
    include_target_history: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """为时间序列预测构造滞后监督学习表。

    特征滞后项中 lag0 表示当前行；如果启用目标自身历史，则从 lag1 开始，
    避免模型直接复制当前目标值。
    """
    if input_window < 1:
        raise ValueError("input_window must be >= 1")
    if prediction_horizon < 0:
        raise ValueError("prediction_horizon must be >= 0")

    missing = [column for column in [*feature_columns, target_column] if column not in df.columns]
    if missing:
        raise KeyError(f"Missing supervised columns: {missing}")

    feature_data: dict[str, pd.Series] = {}
    for column in feature_columns:
        for lag in range(input_window):
            feature_data[f"{column}_lag{lag}"] = df[column].shift(lag)

    if include_target_history:
        for lag in range(1, input_window + 1):
            feature_data[f"{target_column}_lag{lag}"] = df[target_column].shift(lag)

    x = pd.DataFrame(feature_data, index=df.index)
    y = df[target_column].shift(-prediction_horizon).rename(target_column)

    metadata = pd.DataFrame({"row_index": df.index}, index=df.index)
    for column in metadata_columns or []:
        if column in df.columns:
            metadata[column] = df[column]

    frame = pd.concat([x, y, metadata], axis=1).dropna()
    x = frame.loc[:, x.columns]
    y = frame[target_column]
    metadata = frame.loc[:, metadata.columns]
    return x, y, metadata

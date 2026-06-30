"""把逐点异常结果合并成连续事件。"""

import pandas as pd


def merge_contiguous_events(is_anomaly: pd.Series, min_length: int = 1) -> list[tuple[int, int]]:
    """返回连续异常事件在序列中的起止位置。"""
    events: list[tuple[int, int]] = []
    start: int | None = None
    values = is_anomaly.astype(bool).to_list()
    for idx, flag in enumerate(values):
        if flag and start is None:
            start = idx
        if (not flag or idx == len(values) - 1) and start is not None:
            end = idx if flag and idx == len(values) - 1 else idx - 1
            if end - start + 1 >= min_length:
                events.append((start, end))
            start = None
    return events


def events_to_frame(
    is_anomaly: pd.Series,
    residuals: pd.Series | None = None,
    timestamps: pd.Series | None = None,
    min_length: int = 1,
) -> pd.DataFrame:
    """把连续异常事件整理成 DataFrame，便于报告和后续根因定位。"""
    events = merge_contiguous_events(is_anomaly, min_length=min_length)
    rows = []
    for event_id, (start, end) in enumerate(events, start=1):
        row = {
            "event_id": event_id,
            "start_pos": start,
            "end_pos": end,
            "length": end - start + 1,
        }
        if residuals is not None:
            event_residuals = residuals.iloc[start : end + 1]
            row["mean_residual"] = float(event_residuals.mean())
            row["max_residual"] = float(event_residuals.max())
        if timestamps is not None and len(timestamps) > end:
            row["start_time"] = timestamps.iloc[start]
            row["end_time"] = timestamps.iloc[end]
        rows.append(row)
    return pd.DataFrame(rows)

import pandas as pd

from causal_dtwin.data.preprocess import make_lagged_supervised_frame


def test_make_lagged_supervised_frame_aligns_target_horizon() -> None:
    df = pd.DataFrame(
        {
            "FIT101": [1.0, 2.0, 3.0, 4.0],
            "LIT101": [10.0, 20.0, 30.0, 40.0],
            "Normal/Attack": ["Normal"] * 4,
        }
    )
    x, y, meta = make_lagged_supervised_frame(
        df,
        feature_columns=["FIT101"],
        target_column="LIT101",
        input_window=2,
        prediction_horizon=1,
        metadata_columns=["Normal/Attack"],
    )
    assert list(x.columns) == ["FIT101_lag0", "FIT101_lag1"]
    assert y.tolist() == [30.0, 40.0]
    assert meta["row_index"].tolist() == [1, 2]

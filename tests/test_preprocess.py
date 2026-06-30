import pandas as pd

from causal_dtwin.data.preprocess import normalize_column_names


def test_normalize_column_names_strips_whitespace() -> None:
    df = pd.DataFrame({" LIT101 ": [1.0]})
    result = normalize_column_names(df)
    assert list(result.columns) == ["LIT101"]


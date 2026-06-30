import pandas as pd

from causal_dtwin.twin.residual import absolute_residual


def test_absolute_residual() -> None:
    actual = pd.Series([3.0, 1.0])
    predicted = pd.Series([1.0, 2.0])
    result = absolute_residual(actual, predicted)
    assert result.tolist() == [2.0, 1.0]


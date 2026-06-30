import pandas as pd

from causal_dtwin.detection.detector import detect_by_threshold


def test_detect_by_threshold() -> None:
    residuals = pd.Series([0.1, 2.0, 0.3])
    result = detect_by_threshold(residuals, threshold=1.0)
    assert result.tolist() == [False, True, False]


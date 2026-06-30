import numpy as np
import pandas as pd

from causal_dtwin.discovery.local_pc import discover_with_local_pc


def test_local_pc_keeps_lagged_cause() -> None:
    rng = np.random.default_rng(42)
    n = 300
    x = rng.normal(size=n)
    y = np.zeros(n)
    for idx in range(1, n):
        y[idx] = 0.8 * x[idx - 1] + rng.normal(scale=0.1)
    df = pd.DataFrame({"X": x, "Y": y})

    edges, diagnostics = discover_with_local_pc(
        df,
        variables=["X", "Y"],
        max_lag=2,
        alpha=0.05,
        min_score=0.1,
        top_k_parents=1,
        max_condition_set=1,
    )

    assert not diagnostics.empty
    assert (edges["source"].eq("X") & edges["target"].eq("Y")).any()

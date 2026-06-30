import networkx as nx
import pandas as pd

from causal_dtwin.validation.phase3 import format_phase3_report
from causal_dtwin.validation.temporal_cv import temporal_split_indices, validate_scm_temporal


def test_temporal_cv_exports_fold_metrics() -> None:
    graph = nx.DiGraph()
    graph.add_edge("X", "Y")
    df = pd.DataFrame({"X": range(80), "Y": [value * 2 for value in range(80)]})

    result = validate_scm_temporal(
        df,
        graph=graph,
        input_window=2,
        continuous_model="ridge",
        n_splits=2,
        min_train_size=30,
    )

    assert set(result["split"]) == {"train", "calibration"}
    assert result["fold"].nunique() == 2
    assert {"node", "task", "train_rows", "validation_rows"}.issubset(result.columns)


def test_phase3_report_contains_validation_sections() -> None:
    temporal = pd.DataFrame(
        [
            {
                "split": "calibration",
                "node": "Y",
                "task": "regression",
                "r2": 0.9,
                "mean_normalized_residual": 0.1,
            }
        ]
    )
    report = format_phase3_report(
        source="synthetic",
        graph_path="graph.yaml",
        graph_metrics={
            "edge_precision": 1.0,
            "edge_recall": 0.8,
            "edge_f1": 0.8889,
            "structural_hamming_distance": 1.0,
        },
        temporal_cv=temporal,
        natural={"enabled": False},
    )

    assert "Graph validation" in report
    assert "Temporal CV calibration summary" in report
    assert "Y: r2=0.900000" in report


def test_temporal_split_falls_back_for_small_data() -> None:
    splits = temporal_split_indices(n_rows=10, n_splits=3, min_train_size=20)

    assert len(splits) == 1
    assert splits[0][0].stop == 5
    assert splits[0][1].start == 5

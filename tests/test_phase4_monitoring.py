import networkx as nx
import pandas as pd

from causal_dtwin.monitoring.phase4 import (
    affected_mechanisms,
    attach_metadata,
    counterfactual_effect,
    rank_root_causes,
    score_multiscale_mcai,
)
from causal_dtwin.monitoring.mcai import compute_mcai, topology_weights


class DummyScm:
    def residual_table(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "FIT101": (df["FIT101"] - 1.0).abs(),
                "LIT101": (df["LIT101"] - 10.0).abs(),
            },
            index=df.index,
        )


def test_attach_metadata_preserves_attack_labels() -> None:
    attack_df = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2020-01-01", periods=3, freq="s"),
            "Normal/Attack": ["Normal", "Attack", "Attack"],
        }
    )
    scores = pd.DataFrame({"LIT101": [0.1, 2.0, 3.0], "mcai": [0.1, 2.0, 3.0], "is_anomaly": [False, True, True]})

    result = attach_metadata(
        {"data": {"timestamp_column": "Timestamp", "label_column": "Normal/Attack"}},
        attack_df,
        scores,
    )

    assert result["true_attack"].tolist() == [False, True, True]
    assert "mcai" in result.columns


def test_counterfactual_effect_drops_when_affected_residual_is_zeroed() -> None:
    graph = nx.DiGraph([("FIT101", "LIT101")])
    event_df = pd.DataFrame({"FIT101": [0.2, 0.3], "LIT101": [4.0, 5.0]})

    effect = counterfactual_effect("LIT101", graph, event_df, ["FIT101", "LIT101"], aggregate="max")

    assert effect == 4.25
    assert affected_mechanisms("FIT101", graph, ["FIT101", "LIT101"]) == ["FIT101", "LIT101"]


def test_topology_mcai_uses_graph_weights() -> None:
    graph = nx.DiGraph([("FIT101", "LIT101")])
    residuals = pd.DataFrame({"FIT101": [1.0], "LIT101": [3.0]})

    weights = topology_weights(graph, ["FIT101", "LIT101"])
    score = compute_mcai(residuals, aggregate="topology", graph=graph)

    assert weights == {"FIT101": 0.5, "LIT101": 0.5}
    assert score.iloc[0] == 2.0


def test_multiscale_mcai_requires_min_votes() -> None:
    graph = nx.DiGraph([("FIT101", "LIT101")])
    calibration = pd.DataFrame({"FIT101": [0.1] * 30, "LIT101": [0.1] * 30})
    attack = pd.DataFrame({"FIT101": [0.1] * 5 + [5.0] * 10, "LIT101": [0.1] * 5 + [5.0] * 10})

    scores, thresholds = score_multiscale_mcai(
        calibration_residuals=calibration,
        attack_residuals=attack,
        graph=graph,
        aggregate="topology",
        monitor_config={"multi_scale": True, "windows": [2, 4], "window_weights": [0.7, 0.3], "min_votes": 2},
    )

    assert thresholds["multi_scale"] is True
    assert scores["is_anomaly"].any()
    assert scores.loc[scores["is_anomaly"], "vote_count"].min() >= 2


def test_rank_root_causes_prefers_target_with_large_mechanism_residual() -> None:
    graph = nx.DiGraph([("FIT101", "LIT101")])
    calibration = pd.DataFrame({"FIT101": [1.0] * 20, "LIT101": [10.0] * 20})
    monitored = pd.DataFrame(
        {
            "FIT101": [0.1, 0.2, 0.1],
            "LIT101": [8.0, 9.0, 7.5],
            "mcai": [8.0, 9.0, 7.5],
            "is_anomaly": [True, True, True],
        }
    )
    events = pd.DataFrame([{"start_pos": 0, "end_pos": 2, "length": 3, "mean_residual": 8.2}])

    result = rank_root_causes(
        config={"target": "LIT101", "root_cause": {"candidates": ["FIT101", "LIT101"], "target_prior_weight": 1.25}},
        scm=DummyScm(),
        graph=graph,
        calibration_df=calibration,
        monitored=monitored,
        events=events,
        residual_columns=["FIT101", "LIT101"],
        aggregate="max",
    )

    assert result.iloc[0]["variable"] == "LIT101"
    assert {"causal_effect", "shapley_value"}.issubset(result.columns)


def test_rank_root_causes_can_use_graph_candidate_scope() -> None:
    graph = nx.DiGraph([("FIT101", "LIT101"), ("FIT101", "AUX999")])
    calibration = pd.DataFrame({"FIT101": [1.0] * 20, "LIT101": [10.0] * 20, "AUX999": [0.0] * 20})
    monitored = pd.DataFrame(
        {
            "FIT101": [0.1, 0.2, 0.1],
            "LIT101": [8.0, 9.0, 7.5],
            "AUX999": [3.0, 3.5, 3.2],
            "mcai": [8.0, 9.0, 7.5],
            "is_anomaly": [True, True, True],
        }
    )
    events = pd.DataFrame([{"start_pos": 0, "end_pos": 2, "length": 3, "mean_residual": 8.2}])

    result = rank_root_causes(
        config={"target": "LIT101", "root_cause": {"candidate_scope": "graph"}},
        scm=DummyScm(),
        graph=graph,
        calibration_df=calibration,
        monitored=monitored,
        events=events,
        residual_columns=["FIT101", "LIT101"],
        aggregate="max",
    )

    assert "AUX999" in set(result["variable"])

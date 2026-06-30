import pandas as pd

from causal_dtwin.evaluation.root_cause import evaluate_root_cause_ranking, summarize_root_cause_metrics


def test_evaluate_root_cause_ranking_topk_and_mrr() -> None:
    ranking = pd.DataFrame({"variable": ["FIT101", "LIT101", "P101"]})

    result = evaluate_root_cause_ranking(ranking, true_root="LIT101")

    assert result["top_1"] == 0.0
    assert result["top_3"] == 1.0
    assert result["top_5"] == 1.0
    assert result["mrr"] == 0.5


def test_summarize_root_cause_metrics_averages_rows() -> None:
    summary = summarize_root_cause_metrics(
        [
            {"top_1": 1.0, "top_3": 1.0, "top_5": 1.0, "mrr": 1.0},
            {"top_1": 0.0, "top_3": 1.0, "top_5": 1.0, "mrr": 0.5},
        ]
    )

    assert summary["top_1"] == 0.5
    assert summary["mrr"] == 0.75

from pathlib import Path

from causal_dtwin.pipeline.lit101 import run_lit101_pipeline


def test_lit101_pipeline_runs_with_synthetic_data() -> None:
    config = Path("configs/swat_stage1_lit101.yaml")
    result = run_lit101_pipeline(config, force_synthetic=True)
    assert result["threshold"] > 0
    assert not result["events"].empty
    assert not result["root_cause_scores"].empty
    assert result["root_cause_scores"].iloc[0]["variable"] == "LIT101"

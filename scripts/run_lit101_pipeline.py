"""运行简化版 LIT101 复现闭环。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.pipeline.lit101 import run_lit101_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic LIT101 data generation.")
    args = parser.parse_args()
    result = run_lit101_pipeline(args.config, force_synthetic=args.synthetic)
    print(f"source: {result['source']}")
    print(f"threshold: {result['threshold']:.6f}")
    print(f"events: {len(result['events'])}")
    if result["metrics"]:
        print(
            "metrics: "
            f"precision={result['metrics']['precision']:.4f}, "
            f"recall={result['metrics']['recall']:.4f}, "
            f"f1={result['metrics']['f1']:.4f}"
        )
    if not result["root_cause_scores"].empty:
        top = result["root_cause_scores"].iloc[0]
        print(f"top_root_cause: {top['variable']} score={top['score']:.4f}")
    print(f"report: {result['artifacts']['report']}")


if __name__ == "__main__":
    main()

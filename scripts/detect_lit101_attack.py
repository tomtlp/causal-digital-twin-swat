"""检测 LIT101 攻击事件。"""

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
    print(f"events: {len(result['events'])}")
    print(f"predictions: {result['artifacts']['predictions']}")
    print(f"events_csv: {result['artifacts']['events']}")


if __name__ == "__main__":
    main()

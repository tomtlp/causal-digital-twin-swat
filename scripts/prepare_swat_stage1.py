"""准备 SWaT Stage 1 数据。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.pipeline.lit101 import prepare_stage1_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic LIT101 data generation.")
    args = parser.parse_args()
    artifacts = prepare_stage1_dataset(args.config, force_synthetic=args.synthetic)
    print(f"source: {artifacts['source']}")
    print(f"normal_path: {artifacts['normal_path']}")
    print(f"attack_path: {artifacts['attack_path']}")


if __name__ == "__main__":
    main()

"""Phase II：训练并导出 Stage 1 结构因果模型。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.scm.estimation import run_scm_estimation
from causal_dtwin.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--graph", default=None, help="Graph YAML path. Defaults to scm.graph_path, then graph.path.")
    parser.add_argument("--output", default="outputs/models/stage1_scm.joblib")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    result = run_scm_estimation(
        config=config,
        project_root=PROJECT_ROOT,
        graph_path=args.graph,
        output_path=args.output,
        force_synthetic=args.synthetic,
    )
    print(f"source: {result['source']}")
    print(f"graph: {result['graph_path']}")
    print(f"nodes: {len(result['parent_table'])}")
    print(f"mechanisms: {len(result['mechanism_table'])}")
    print(f"model: {result['artifacts']['model']}")
    print(f"mechanisms_csv: {result['artifacts']['mechanisms']}")
    print(f"performance_csv: {result['artifacts']['performance']}")
    print(f"report: {result['artifacts']['report']}")


if __name__ == "__main__":
    main()

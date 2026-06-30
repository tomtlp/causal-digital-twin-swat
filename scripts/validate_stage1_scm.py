"""运行 Phase III：对 Stage 1 SCM 做模型验证。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.utils.config import load_yaml
from causal_dtwin.validation.phase3 import run_phase3_validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase III：验证 Stage 1 SCM。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml", help="实验配置文件。")
    parser.add_argument("--graph", default=None, help="可选：覆盖 Phase III 使用的 DAG 路径。")
    parser.add_argument("--rows", type=int, default=None, help="可选：临时覆盖 Phase III normal 数据行数上限。")
    parser.add_argument("--synthetic", action="store_true", help="使用合成数据做快速 smoke test。")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    if args.rows is not None:
        config.setdefault("validation", {})["sample_limit"] = args.rows

    result = run_phase3_validation(
        config=config,
        project_root=PROJECT_ROOT,
        graph_path=args.graph,
        force_synthetic=args.synthetic,
    )

    graph_metrics = result["graph_metrics"]
    temporal_cv = result["temporal_cv"]
    natural = result["natural_experiment"]
    print(f"source: {result['source']}")
    print(f"graph_path: {result['graph_path']}")
    print(
        "graph_validation: "
        f"precision={graph_metrics['edge_precision']:.4f}, "
        f"recall={graph_metrics['edge_recall']:.4f}, "
        f"f1={graph_metrics['edge_f1']:.4f}, "
        f"shd={graph_metrics['structural_hamming_distance']:.0f}"
    )

    calibration = temporal_cv.loc[temporal_cv["split"].eq("calibration")]
    print("temporal_cv:")
    print(calibration.to_string(index=False))

    if natural.get("enabled"):
        metrics = natural["metrics"]
        shift = natural["shift"]
        print(
            "natural_experiment: "
            f"threshold={natural['threshold']:.4f}, "
            f"events={len(natural['events'])}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"f1={metrics['f1']:.4f}, "
            f"mean_shift={shift['mean_shift']:.4f}"
        )

    print("artifacts:")
    for name, path in result["artifacts"].items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()

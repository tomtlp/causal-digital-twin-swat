"""Phase IV：使用 51 变量 SCM 运行 SWaT 因果监控。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.monitoring.phase4 import run_phase4_monitoring
from causal_dtwin.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 swat51_scm.joblib 运行 Phase IV 监控。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--model", default="outputs/models/swat51_scm.joblib")
    parser.add_argument("--attack-id", type=int, default=None, help="覆盖配置中的 focus_attack_ids。")
    parser.add_argument("--normal-rows", type=int, default=None, help="读取 normal Excel 的行数；默认沿用配置。")
    parser.add_argument("--attack-rows", type=int, default=None, help="读取 attack Excel 的行数；默认沿用配置。")
    parser.add_argument("--all-attack-rows", action="store_true", help="读取完整 attack Excel。")
    parser.add_argument("--candidate-scope", choices=["graph", "configured"], default="graph")
    parser.add_argument("--aggregate", choices=["topology", "max", "mean"], default=None)
    parser.add_argument("--quantile", type=float, default=None)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--output-prefix", default="swat51_phase4")
    parser.add_argument("--retrain-if-missing", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    config.setdefault("monitoring", {})["model_path"] = args.model
    config["monitoring"]["output_prefix"] = args.output_prefix
    if args.aggregate is not None:
        config["monitoring"]["mcai_aggregate"] = args.aggregate
    if args.quantile is not None:
        config["monitoring"]["quantile"] = args.quantile
    if args.min_votes is not None:
        config["monitoring"]["min_votes"] = args.min_votes
    config.setdefault("root_cause", {})["candidate_scope"] = args.candidate_scope

    if args.attack_id is not None:
        config.setdefault("attack_window", {})["focus_attack_ids"] = [args.attack_id]
    if args.normal_rows is not None:
        config.setdefault("data", {})["normal_sample_limit"] = args.normal_rows
    if args.all_attack_rows:
        config.setdefault("data", {})["attack_sample_limit"] = None
    elif args.attack_rows is not None:
        config.setdefault("data", {})["attack_sample_limit"] = args.attack_rows

    result = run_phase4_monitoring(
        config=config,
        project_root=PROJECT_ROOT,
        model_path=args.model,
        force_synthetic=args.synthetic,
        retrain_if_missing=args.retrain_if_missing,
    )

    metrics = result["metrics"]
    root_causes = result["root_causes"]
    top_root = "unknown" if root_causes.empty else str(root_causes.iloc[0]["variable"])
    print(f"source: {result['source']}")
    print(f"model_path: {result['model_path']}")
    print(f"threshold: {result['threshold']:.6f}")
    print(f"events: {len(result['events'])}")
    print(f"metrics: precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}")
    print(f"top_root_cause: {top_root}")
    print("artifacts:")
    for name, path in result["artifacts"].items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()

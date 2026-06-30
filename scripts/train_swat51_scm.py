"""Phase II：使用 51 变量 learned graph 训练 SWaT SCM。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.scm.estimation import run_scm_estimation
from causal_dtwin.utils.config import load_yaml, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 swat51 learned graph 训练完整变量 SCM。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--graph", default="outputs/reports/swat51_learned_graph.yaml")
    parser.add_argument("--output", default="outputs/models/swat51_scm.joblib")
    parser.add_argument("--normal-rows", type=int, default=None, help="读取 normal Excel 的行数；默认沿用配置。")
    parser.add_argument("--scm-rows", type=int, default=None, help="SCM 训练前再截断 normal 行数；默认沿用配置。")
    parser.add_argument("--all-rows", action="store_true", help="读取并训练全部 normal 行，不使用配置中的采样上限。")
    parser.add_argument("--continuous-model", default=None, choices=["random_forest", "extra_trees", "ridge", "linear"])
    parser.add_argument("--actuator-model", default=None, choices=["logistic", "random_forest"])
    parser.add_argument("--prediction-detail-limit", type=int, default=500000)
    parser.add_argument("--output-prefix", default="swat51_scm")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    graph_path = resolve_project_path(args.graph, PROJECT_ROOT)
    if not graph_path.exists():
        raise FileNotFoundError(
            f"找不到 51 变量 learned graph：{graph_path}。请先运行 scripts/learn_swat51_graph.py。"
        )

    config.setdefault("scm", {})["graph_path"] = str(graph_path)
    config["scm"]["output_prefix"] = args.output_prefix
    config["scm"]["prediction_detail_limit"] = args.prediction_detail_limit
    if args.continuous_model:
        config["scm"]["continuous_model"] = args.continuous_model
    if args.actuator_model:
        config["scm"]["actuator_model"] = args.actuator_model

    config.setdefault("data", {})
    if args.all_rows:
        config["data"]["normal_sample_limit"] = None
        config["scm"]["sample_limit"] = None
    else:
        if args.normal_rows is not None:
            config["data"]["normal_sample_limit"] = args.normal_rows
        if args.scm_rows is not None:
            config["scm"]["sample_limit"] = args.scm_rows

    result = run_scm_estimation(
        config=config,
        project_root=PROJECT_ROOT,
        graph_path=graph_path,
        output_path=args.output,
        force_synthetic=args.synthetic,
    )
    print(f"source: {result['source']}")
    print(f"graph: {result['graph_path']}")
    print(f"variables: {len(result['variables'])}")
    print(f"mechanisms: {len(result['mechanism_table'])}")
    print(f"model: {result['artifacts']['model']}")
    print(f"report: {result['artifacts']['report']}")


if __name__ == "__main__":
    main()

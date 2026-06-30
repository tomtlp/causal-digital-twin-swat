"""运行 Phase IV：使用已训练 SCM 做因果实时监控。"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.monitoring.phase4 import run_phase4_monitoring
from causal_dtwin.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase IV：运行 SCM/MCAI 因果监控。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml", help="实验配置文件。")
    parser.add_argument("--model", default=None, help="可选：覆盖已训练 SCM 模型路径。")
    parser.add_argument("--synthetic", action="store_true", help="使用合成数据做快速 smoke test。")
    parser.add_argument("--retrain-if-missing", action="store_true", help="模型不存在时允许重新训练 SCM。")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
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
    print("root_causes:")
    print(root_causes.head(5).to_string(index=False))
    print("artifacts:")
    for name, path in result["artifacts"].items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()

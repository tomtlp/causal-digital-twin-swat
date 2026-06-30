"""批量评估 SWaT 攻击清单中的多个攻击窗口。"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.evaluation.root_cause import evaluate_root_cause_ranking, summarize_root_cause_metrics
from causal_dtwin.monitoring.phase4 import run_phase4_monitoring
from causal_dtwin.utils.config import load_yaml, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description="在多个 SWaT 攻击片段上评估 Phase IV。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--ids", nargs="*", type=int, default=None, help="指定 Attack #；留空则使用配置中的 focus_attack_ids。")
    parser.add_argument("--limit", type=int, default=None, help="最多评估多少个攻击。")
    parser.add_argument("--model", default=None, help="可选：覆盖 SCM 模型路径。")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", default="outputs/reports/stage1_phase4_attack_summary.csv")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    attack_list = load_attack_list(config)
    attack_ids = args.ids or config.get("attack_window", {}).get("focus_attack_ids") or attack_list["Attack #"].dropna().astype(int).tolist()
    attack_ids = attack_ids[: args.limit] if args.limit else attack_ids

    rows: list[dict[str, Any]] = []
    root_metric_rows: list[dict[str, float]] = []
    for attack_id in attack_ids:
        attack_row = attack_list.loc[attack_list["Attack #"].eq(attack_id)]
        if attack_row.empty or pd.isna(attack_row.iloc[0].get("End Time")):
            continue
        run_config = copy_for_attack(config, attack_id)
        result = run_phase4_monitoring(
            config=run_config,
            project_root=PROJECT_ROOT,
            model_path=args.model,
            force_synthetic=args.synthetic,
            retrain_if_missing=False,
        )
        true_root = normalize_attack_point(attack_row.iloc[0].get("Attack Point"))
        root_metrics = evaluate_root_cause_ranking(result["root_causes"], true_root=true_root)
        root_metric_rows.append(root_metrics)
        rows.append(
            {
                "attack_id": attack_id,
                "attack_point": attack_row.iloc[0].get("Attack Point"),
                "true_root": true_root,
                "events": len(result["events"]),
                "precision": result["metrics"]["precision"],
                "recall": result["metrics"]["recall"],
                "f1": result["metrics"]["f1"],
                "top_root_cause": result["summary"]["top_root_cause"],
                **root_metrics,
            }
        )
        print(f"attack #{attack_id}: f1={result['metrics']['f1']:.4f}, top_root={result['summary']['top_root_cause']}")

    output_path = resolve_project_path(args.output, PROJECT_ROOT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    aggregate = summarize_numeric(summary)
    aggregate.update({f"root_{key}": value for key, value in summarize_root_cause_metrics(root_metric_rows).items()})
    aggregate_path = output_path.with_suffix(".summary.json")
    aggregate_path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {output_path}")
    print(f"aggregate: {aggregate_path}")


def load_attack_list(config: dict[str, Any]) -> pd.DataFrame:
    """读取 SWaT 攻击清单。"""
    path = resolve_project_path(config["attack_window"]["list_path"], PROJECT_ROOT)
    frame = pd.read_excel(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def copy_for_attack(config: dict[str, Any], attack_id: int) -> dict[str, Any]:
    """复制配置，并把关注攻击窗口改成指定 Attack #。"""
    copied = json.loads(json.dumps(config))
    copied.setdefault("attack_window", {})["focus_attack_ids"] = [int(attack_id)]
    return copied


def normalize_attack_point(value: Any) -> str | None:
    """把 Attack Point 归一化为变量名，如 LIT-101 -> LIT101。"""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().split()[0]
    if "No Physical" in str(value):
        return None
    return text.replace("-", "").replace(" ", "").upper()


def summarize_numeric(summary: pd.DataFrame) -> dict[str, float]:
    """汇总多个攻击场景的数值指标均值。"""
    if summary.empty:
        return {}
    result = {"attacks_evaluated": float(len(summary))}
    for column in ["events", "precision", "recall", "f1", "top_1", "top_3", "top_5", "mrr"]:
        if column in summary.columns:
            result[f"mean_{column}"] = float(pd.to_numeric(summary[column], errors="coerce").mean())
    return result


if __name__ == "__main__":
    main()

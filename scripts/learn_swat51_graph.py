"""Phase I：从 SWaT normal 数据学习 51 变量因果图。"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.data.load_swat import load_swat_table
from causal_dtwin.data.preprocess import clean_stage1_frame, normalize_column_names
from causal_dtwin.discovery.graph_compare import compare_graphs
from causal_dtwin.discovery.constraints import apply_edge_constraints
from causal_dtwin.discovery.graph_export import edges_to_digraph, export_graph_yaml
from causal_dtwin.discovery.pipeline import discover_graph_from_config
from causal_dtwin.discovery.structure_validation import graph_structure_compliance, variable_type
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.graph.visualization import save_graph_plot
from causal_dtwin.utils.config import load_yaml, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description="学习 SWaT 51 变量因果图。")
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--rows", type=int, default=50000, help="normal 数据读取行数。")
    parser.add_argument("--method", choices=["local_pc", "tdmi", "tigramite", "causallearn"], default="local_pc")
    parser.add_argument("--output", default="outputs/reports/swat51_learned_graph.yaml")
    parser.add_argument("--reference", default=None, help="可选：51 变量专家图，用于计算 SHD。")
    parser.add_argument(
        "--skip-required-edges",
        action="store_true",
        help="不把配置中的 required_edges 注入 51 变量 learned graph。",
    )
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    normal_df, variables = load_swat51_normal(config, rows=args.rows)
    config.setdefault("graph_discovery", {})["method"] = args.method
    config["graph_discovery"]["sample_limit"] = args.rows
    config["graph_discovery"]["use_domain_constraints"] = False
    config["variables"] = split_variables(variables)

    result = discover_graph_from_config(normal_df, variables, config)
    if not args.skip_required_edges:
        result.edges = apply_edge_constraints(
            result.edges,
            required_edges=config.get("graph_discovery", {}).get("required_edges", []),
            forbidden_edges=[],
            allowed_edges=[],
        )
        result.graph = edges_to_digraph(nodes=variables, edges=result.edges)
    output_path = resolve_project_path(args.output, PROJECT_ROOT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_graph_yaml(result.graph, output_path)
    result.edges.to_csv(output_path.with_suffix(".edges.csv"), index=False)
    if result.diagnostics is not None:
        result.diagnostics.to_csv(output_path.with_suffix(".diagnostics.csv"), index=False)
    save_graph_plot(result.graph, output_path.with_suffix(".png"))

    compliance = graph_structure_compliance(result.graph, result.edges)
    reference_path = resolve_project_path(args.reference, PROJECT_ROOT) if args.reference else None
    if reference_path and reference_path.exists():
        reference = build_digraph(load_graph_config(reference_path))
        compliance.update(compare_graphs(reference, result.graph))
    metrics_path = output_path.with_suffix(".structure_metrics.json")
    metrics_path.write_text(json.dumps(compliance, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"variables: {len(variables)}")
    print(f"rows: {len(normal_df)}")
    print(f"edges: {len(result.edges)}")
    print(f"pcc: {compliance['pcc']:.4f}")
    print(f"tcc: {compliance['tcc']:.4f}")
    if "structural_hamming_distance" in compliance:
        print(f"shd: {compliance['structural_hamming_distance']:.0f}")
    print(f"graph: {output_path}")
    print(f"metrics: {metrics_path}")


def load_swat51_normal(config: dict, rows: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """加载 SWaT normal 数据，并从表头推断全部过程变量。"""
    data_cfg = config.get("data", {})
    path = resolve_project_path(data_cfg["normal_file"], PROJECT_ROOT)
    timestamp_column = data_cfg.get("timestamp_column", "Timestamp")
    label_column = data_cfg.get("label_column", "Normal/Attack")
    raw = normalize_column_names(load_swat_table(path, nrows=rows))
    variables = infer_process_variables(raw, timestamp_column=timestamp_column, label_column=label_column)
    cleaned = clean_stage1_frame(
        raw,
        variables=variables,
        timestamp_column=timestamp_column,
        label_column=label_column,
        default_label="Normal",
    )
    return cleaned, variables


def infer_process_variables(df: pd.DataFrame, timestamp_column: str, label_column: str) -> list[str]:
    """从 SWaT 表头中识别传感器和执行器变量。"""
    excluded = {timestamp_column.strip().lower(), label_column.strip().lower()}
    variables = []
    for column in df.columns:
        name = str(column).strip()
        if not name or name.lower() in excluded:
            continue
        if variable_type(name) in {"sensor", "actuator"}:
            variables.append(name)
    return list(dict.fromkeys(variables))


def split_variables(variables: list[str]) -> dict[str, list[str]]:
    """把变量按传感器/执行器拆回配置结构。"""
    sensors = [variable for variable in variables if variable_type(variable) == "sensor"]
    actuators = [variable for variable in variables if variable_type(variable) == "actuator"]
    return {"sensors": sensors, "actuators": actuators}


if __name__ == "__main__":
    main()

"""从 SWaT normal 数据学习 Stage 1 因果图。"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.baseline.data import all_variables
from causal_dtwin.data.load_swat import load_swat_table
from causal_dtwin.data.preprocess import clean_stage1_frame
from causal_dtwin.discovery.graph_compare import compare_graphs
from causal_dtwin.discovery.graph_export import edges_to_digraph, export_graph_yaml
from causal_dtwin.discovery.pipeline import discover_graph_from_config
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.graph.visualization import save_graph_plot
from causal_dtwin.utils.config import load_yaml, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swat_stage1_lit101.yaml")
    parser.add_argument("--method", choices=["local_pc", "tdmi", "tigramite", "causallearn"], default=None)
    parser.add_argument("--rows", type=int, default=None, help="Override graph_discovery.sample_limit.")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    if args.method:
        config.setdefault("graph_discovery", {})["method"] = args.method
    if args.rows:
        config.setdefault("graph_discovery", {})["sample_limit"] = args.rows

    variables = all_variables(config)
    normal_df, source = load_phase1_normal_data(config, variables, force_synthetic=args.synthetic)
    result = discover_graph_from_config(normal_df, variables, config)

    output_path = resolve_project_path(
        config.get("graph_discovery", {}).get("output_path", "outputs/reports/stage1_learned_graph.yaml"),
        PROJECT_ROOT,
    )
    export_graph_yaml(result.graph, output_path)

    edges_path = output_path.with_suffix(".edges.csv")
    result.edges.to_csv(edges_path, index=False)

    raw_graph = None
    raw_edges_path = output_path.with_suffix(".raw_edges.csv")
    raw_output_path = output_path.with_name(output_path.stem + "_raw.yaml")
    raw_plot_path = output_path.with_name(output_path.stem + "_raw.png")
    if result.raw_edges is not None:
        result.raw_edges.to_csv(raw_edges_path, index=False)
        raw_graph = edges_to_digraph(nodes=variables, edges=result.raw_edges)
        export_graph_yaml(raw_graph, raw_output_path)
        save_graph_plot(raw_graph, raw_plot_path)

    diagnostics_path = output_path.with_suffix(".diagnostics.csv")
    if result.diagnostics is not None:
        result.diagnostics.to_csv(diagnostics_path, index=False)

    learned_plot_path = output_path.with_suffix(".png")
    save_graph_plot(result.graph, learned_plot_path)

    compare_path = output_path.with_suffix(".compare.json")
    compare_report_path = output_path.with_suffix(".compare.txt")
    raw_compare_path = output_path.with_suffix(".raw_compare.json")
    raw_compare_report_path = output_path.with_suffix(".raw_compare.txt")
    reference_path = resolve_project_path(
        config.get("graph_discovery", {}).get("compare_with", config["graph"]["path"]),
        PROJECT_ROOT,
    )
    if reference_path.exists():
        reference = build_digraph(load_graph_config(reference_path))
        metrics = compare_graphs(reference, result.graph)
        compare_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        compare_report_path.write_text(format_compare_report(metrics), encoding="utf-8")
        if raw_graph is not None:
            raw_metrics = compare_graphs(reference, raw_graph)
            raw_compare_path.write_text(json.dumps(raw_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            raw_compare_report_path.write_text(format_compare_report(raw_metrics), encoding="utf-8")
            print(f"raw_edge_f1: {raw_metrics['edge_f1']:.4f}")
            print(f"raw_shd: {raw_metrics['structural_hamming_distance']:.0f}")
        print(f"edge_f1: {metrics['edge_f1']:.4f}")
        print(f"shd: {metrics['structural_hamming_distance']:.0f}")

    print(f"source: {source}")
    print(f"method: {result.method}")
    print(f"rows: {len(normal_df)}")
    print(f"edges: {len(result.edges)}")
    print(f"graph: {output_path}")
    print(f"edge_table: {edges_path}")
    if result.raw_edges is not None:
        print(f"raw_edges: {raw_edges_path}")
        print(f"raw_graph: {raw_output_path}")
    if result.diagnostics is not None:
        print(f"diagnostics: {diagnostics_path}")
    print(f"graph_plot: {learned_plot_path}")


def load_phase1_normal_data(config: dict, variables: list[str], force_synthetic: bool = False) -> tuple[pd.DataFrame, str]:
    """只加载 Phase I 需要的 normal 数据，避免读取庞大的 attack Excel。"""
    if force_synthetic:
        from causal_dtwin.baseline.data import synthetic_frames

        normal_df, _ = synthetic_frames(config)
        return normal_df, "synthetic"

    data_cfg = config.get("data", {})
    graph_cfg = config.get("graph_discovery", {})
    normal_file = data_cfg.get("normal_file")
    if not normal_file:
        raise ValueError("Phase I requires data.normal_file to load normal operating data.")

    timestamp_column = data_cfg.get("timestamp_column", "Timestamp")
    label_column = data_cfg.get("label_column", "Normal/Attack")
    required_columns = [timestamp_column, label_column, *variables]
    rows = graph_cfg.get("sample_limit", data_cfg.get("normal_sample_limit"))
    path = resolve_project_path(normal_file, PROJECT_ROOT)
    normal_df = clean_stage1_frame(
        load_swat_table(path, required_columns=required_columns, nrows=int(rows) if rows else None),
        variables=variables,
        timestamp_column=timestamp_column,
        label_column=label_column,
        default_label="Normal",
    )
    return normal_df.reset_index(drop=True), "real"


def format_compare_report(metrics: dict) -> str:
    """生成手工图 vs 学习图的可读比较报告。"""
    lines = [
        "Stage 1 learned graph vs hand-crafted graph",
        f"edge_precision: {metrics['edge_precision']:.6f}",
        f"edge_recall: {metrics['edge_recall']:.6f}",
        f"edge_f1: {metrics['edge_f1']:.6f}",
        f"structural_hamming_distance: {metrics['structural_hamming_distance']:.0f}",
        f"reference_edges: {metrics['reference_edges']}",
        f"candidate_edges: {metrics['candidate_edges']}",
        "",
        "matched_edges:",
        *[f"  {source} -> {target}" for source, target in metrics["matched_edges"]],
        "",
        "missing_edges:",
        *[f"  {source} -> {target}" for source, target in metrics["missing_edges"]],
        "",
        "extra_edges:",
        *[f"  {source} -> {target}" for source, target in metrics["extra_edges"]],
        "",
        "reversed_edges:",
        *[f"  {source} -> {target}" for source, target in metrics["reversed_edges"]],
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

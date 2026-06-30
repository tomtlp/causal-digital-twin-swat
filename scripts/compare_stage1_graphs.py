"""比较学习图和 Stage 1 手工专家图。"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from causal_dtwin.discovery.graph_compare import compare_graphs
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="configs/swat_stage1_graph.yaml")
    parser.add_argument("--candidate", default="outputs/reports/stage1_learned_graph.yaml")
    args = parser.parse_args()

    reference = build_digraph(load_graph_config(PROJECT_ROOT / args.reference))
    candidate = build_digraph(load_graph_config(PROJECT_ROOT / args.candidate))
    metrics = compare_graphs(reference, candidate)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

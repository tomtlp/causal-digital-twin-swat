"""Phase I 因果图发现编排入口。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.discovery.base import DiscoveryResult
from causal_dtwin.discovery.causallearn_pc import discover_with_causallearn_pc
from causal_dtwin.discovery.constraints import apply_edge_constraints
from causal_dtwin.discovery.graph_export import edges_to_digraph
from causal_dtwin.discovery.local_pc import discover_with_local_pc
from causal_dtwin.discovery.tdmi import lagged_parent_scores, select_candidate_edges
from causal_dtwin.discovery.tigramite_pcmci import discover_with_tigramite


def discover_graph_from_config(df: pd.DataFrame, variables: list[str], config: dict) -> DiscoveryResult:
    """根据配置选择后端并学习有向因果图。"""
    cfg = config.get("graph_discovery", {})
    method = str(cfg.get("method", "tdmi")).lower()
    max_lag = int(cfg.get("max_lag", 5))
    min_score = float(cfg.get("min_score", 0.08))
    top_k = int(cfg.get("top_k_parents", 3))
    alpha = float(cfg.get("alpha", 0.05))
    diagnostics = None

    if method in {"local_pc", "local-pc", "pc_local"}:
        edges, diagnostics = discover_with_local_pc(
            df,
            variables=variables,
            max_lag=max_lag,
            alpha=alpha,
            min_score=min_score,
            top_k_parents=top_k,
            max_condition_set=int(cfg.get("max_condition_set", 2)),
            condition_on_target_lags=bool(cfg.get("condition_on_target_lags", True)),
        )
    elif method in {"tigramite", "pcmci", "pcmci+"}:
        edges = discover_with_tigramite(
            df,
            variables=variables,
            max_lag=max_lag,
            alpha=alpha,
            min_score=min_score,
            top_k_parents=top_k,
        )
    elif method in {"causal-learn", "causallearn", "pc"}:
        edges = discover_with_causallearn_pc(
            df,
            variables=variables,
            max_lag=max_lag,
            alpha=alpha,
            min_score=min_score,
            top_k_parents=top_k,
        )
    else:
        scores = lagged_parent_scores(df, variables=variables, max_lag=max_lag)
        edges = select_candidate_edges(scores, min_score=min_score, top_k_parents=top_k)
        edges["method"] = "tdmi"

    raw_edges = edges.copy()
    if bool(cfg.get("use_domain_constraints", True)):
        edges = apply_edge_constraints(
            edges,
            required_edges=cfg.get("required_edges", []),
            forbidden_edges=cfg.get("forbidden_edges", []),
            allowed_edges=cfg.get("allowed_edges", []),
        )
    graph = edges_to_digraph(nodes=variables, edges=edges)
    return DiscoveryResult(graph=graph, edges=edges, method=method, diagnostics=diagnostics, raw_edges=raw_edges)

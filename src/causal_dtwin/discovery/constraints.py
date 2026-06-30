"""学习因果图时使用的领域约束和时间约束。"""

from __future__ import annotations

import pandas as pd


def apply_edge_constraints(
    edges: pd.DataFrame,
    required_edges: list[dict] | None = None,
    forbidden_edges: list[dict] | None = None,
    allowed_edges: list[dict] | None = None,
) -> pd.DataFrame:
    """应用 required / forbidden / allowed 边约束。"""
    result = edges.copy()
    if result.empty:
        result = pd.DataFrame(columns=["source", "target", "lag", "score"])

    allowed = {
        (str(edge["source"]), str(edge["target"]))
        for edge in allowed_edges or []
        if "source" in edge and "target" in edge
    }
    if allowed and not result.empty:
        keep = [
            (str(row.source), str(row.target)) in allowed
            for row in result.itertuples(index=False)
        ]
        result = result.loc[keep].copy()

    forbidden = {
        (str(edge["source"]), str(edge["target"]))
        for edge in forbidden_edges or []
        if "source" in edge and "target" in edge
    }
    if forbidden and not result.empty:
        keep = [
            (str(row.source), str(row.target)) not in forbidden
            for row in result.itertuples(index=False)
        ]
        result = result.loc[keep].copy()

    existing = {(str(row.source), str(row.target)) for row in result.itertuples(index=False)}
    required_rows = []
    for edge in required_edges or []:
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        if (source, target) in existing:
            continue
        required_rows.append(
            {
                "source": source,
                "target": target,
                "lag": int(edge.get("lag", 1)),
                "score": float(edge.get("score", 1.0)),
                "constraint": "required",
            }
        )
    if required_rows:
        result = pd.concat([result, pd.DataFrame(required_rows)], ignore_index=True)
    if "constraint" not in result.columns:
        result["constraint"] = ""
    return result.reset_index(drop=True)

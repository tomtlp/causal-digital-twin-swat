"""可选的 Tigramite PCMCI 适配器。"""

from __future__ import annotations

import pandas as pd

from causal_dtwin.discovery.tdmi import lagged_parent_scores, select_candidate_edges


def discover_with_tigramite(
    df: pd.DataFrame,
    variables: list[str],
    max_lag: int = 5,
    alpha: float = 0.05,
    min_score: float = 0.08,
    top_k_parents: int = 3,
) -> pd.DataFrame:
    """在 Tigramite 可用时使用 PCMCI 发现候选边。

    由于部分本地环境可能没有安装 Tigramite，这里保留 TDMI fallback。
    """
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except Exception:
        scores = lagged_parent_scores(df, variables=variables, max_lag=max_lag)
        result = select_candidate_edges(scores, min_score=min_score, top_k_parents=top_k_parents)
        result["method"] = "tdmi_fallback"
        return result

    data = df.loc[:, variables].apply(pd.to_numeric, errors="coerce").dropna().to_numpy()
    dataframe = pp.DataFrame(data, var_names=variables)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic"))
    results = pcmci.run_pcmci(tau_max=max_lag, pc_alpha=alpha)
    q_matrix = pcmci.get_corrected_pvalues(p_matrix=results["p_matrix"], tau_max=max_lag, fdr_method="fdr_bh")
    val_matrix = results["val_matrix"]

    rows = []
    for source_idx, source in enumerate(variables):
        for target_idx, target in enumerate(variables):
            if source == target:
                continue
            for lag in range(1, max_lag + 1):
                p_value = float(q_matrix[source_idx, target_idx, lag])
                if p_value <= alpha:
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "lag": lag,
                            "score": abs(float(val_matrix[source_idx, target_idx, lag])),
                            "p_value": p_value,
                            "method": "tigramite_pcmci",
                        }
                    )
    edges = pd.DataFrame(rows)
    if edges.empty:
        return pd.DataFrame(columns=["source", "target", "lag", "score", "p_value", "method"])
    return select_candidate_edges(edges, min_score=min_score, top_k_parents=top_k_parents)

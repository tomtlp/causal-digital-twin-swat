import pandas as pd

from causal_dtwin.discovery.pipeline import discover_graph_from_config


def test_discover_graph_from_config_keeps_required_edge() -> None:
    df = pd.DataFrame(
        {
            "A": range(30),
            "B": range(1, 31),
            "C": [1, 0] * 15,
        }
    )
    config = {
        "graph_discovery": {
            "method": "tdmi",
            "max_lag": 2,
            "min_score": 0.1,
            "top_k_parents": 1,
            "required_edges": [{"source": "C", "target": "A"}],
            "forbidden_edges": [{"source": "A", "target": "C"}],
        }
    }
    result = discover_graph_from_config(df, ["A", "B", "C"], config)

    assert result.graph.has_edge("C", "A")
    assert not result.graph.has_edge("A", "C")


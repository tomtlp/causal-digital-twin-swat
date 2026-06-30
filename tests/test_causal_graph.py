from causal_dtwin.graph.causal_graph import build_digraph


def test_build_digraph_adds_configured_edge() -> None:
    graph = build_digraph(
        {
            "nodes": ["FIT101", "LIT101"],
            "edges": [{"source": "FIT101", "target": "LIT101"}],
        }
    )
    assert graph.has_edge("FIT101", "LIT101")


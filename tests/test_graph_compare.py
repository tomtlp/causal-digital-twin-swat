import networkx as nx

from causal_dtwin.discovery.graph_compare import compare_graphs


def test_compare_graphs_counts_missing_and_extra_edges() -> None:
    reference = nx.DiGraph()
    reference.add_edges_from([("A", "B"), ("B", "C")])
    candidate = nx.DiGraph()
    candidate.add_edges_from([("A", "B"), ("C", "B")])

    metrics = compare_graphs(reference, candidate)

    assert metrics["edge_precision"] == 0.5
    assert metrics["edge_recall"] == 0.5
    assert ("B", "C") in metrics["missing_edges"]
    assert ("C", "B") in metrics["extra_edges"]


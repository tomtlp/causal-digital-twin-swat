import networkx as nx
import pandas as pd
import yaml

from causal_dtwin.scm.estimation import run_scm_estimation
from causal_dtwin.scm.structural_model import StructuralCausalModel


def test_scm_exports_parent_and_mechanism_tables() -> None:
    graph = nx.DiGraph()
    graph.add_edges_from([("X", "Y")])
    df = pd.DataFrame({"X": range(30), "Y": [value * 2 for value in range(30)]})

    scm = StructuralCausalModel(graph=graph, input_window=2, continuous_model="ridge").fit(df)

    parent_table = scm.parent_table()
    mechanism_table = scm.mechanism_table()

    assert parent_table.loc[parent_table["node"].eq("Y"), "parents"].iloc[0] == "X"
    assert mechanism_table.loc[mechanism_table["node"].eq("Y"), "task"].iloc[0] == "regression"
    assert "Y(t) = f_Y" in mechanism_table.loc[mechanism_table["node"].eq("Y"), "equation"].iloc[0]


def test_scm_estimation_loads_variables_from_graph_nodes(tmp_path) -> None:
    graph_path = tmp_path / "graph.yaml"
    graph_path.write_text(
        yaml.safe_dump(
            {
                "nodes": ["FIT101", "LIT101", "AUX999"],
                "edges": [
                    {"source": "FIT101", "target": "LIT101"},
                    {"source": "FIT101", "target": "AUX999"},
                ],
            }
        ),
        encoding="utf-8",
    )
    config = {
        "experiment": {"random_seed": 42},
        "data": {"train_fraction": 0.7},
        "synthetic": {"n_normal": 120, "n_attack": 80, "attack_start": 20, "attack_end": 40},
        "variables": {
            "sensors": ["LIT101", "FIT101"],
            "actuators": ["MV101", "P101", "P102"],
        },
        "target": "LIT101",
        "graph": {"path": str(graph_path)},
        "scm": {
            "graph_path": str(graph_path),
            "sample_limit": 100,
            "input_window": 2,
            "continuous_model": "ridge",
            "prediction_detail_limit": 20,
            "output_prefix": "test_scm",
        },
        "outputs": {
            "model_dir": str(tmp_path / "models"),
            "report_dir": str(tmp_path / "reports"),
            "figure_dir": str(tmp_path / "figures"),
        },
    }

    result = run_scm_estimation(
        config=config,
        project_root=tmp_path,
        graph_path=graph_path,
        output_path=tmp_path / "models" / "test.joblib",
        force_synthetic=True,
    )

    assert "AUX999" in result["variables"]
    assert result["artifacts"]["model"].exists()
    assert result["artifacts"]["report"].name == "test_scm_report.txt"
    assert len(result["prediction_details"]) <= 20

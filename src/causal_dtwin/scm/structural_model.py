"""由局部节点机制组成的结构因果模型。"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import pandas as pd

from causal_dtwin.scm.estimators import make_node_estimator
from causal_dtwin.scm.node_model import NodeMechanism


@dataclass
class StructuralCausalModel:
    """轻量级 SCM。

    图中的每个非源节点都会拟合一个 NodeMechanism。
    源节点没有父节点，当前阶段只记录其作为外生变量，不拟合机制。
    """

    graph: nx.DiGraph
    input_window: int = 5
    continuous_model: str = "random_forest"
    actuator_model: str = "logistic"
    random_state: int = 42
    mechanisms: dict[str, NodeMechanism] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "StructuralCausalModel":
        """为每个有父节点的图节点拟合局部机制。"""
        for node in self.graph.nodes:
            if node not in df.columns:
                continue
            parents = [parent for parent in self.graph.predecessors(node) if parent in df.columns]
            if not parents:
                continue
            estimator, task = make_node_estimator(
                df[node],
                continuous_model=self.continuous_model,
                actuator_model=self.actuator_model,
                random_state=self.random_state,
            )
            mechanism = NodeMechanism(
                node=node,
                parents=parents,
                estimator=estimator,
                task=task,
                input_window=self.input_window,
            )
            mechanism.fit(df)
            self.mechanisms[node] = mechanism
        return self

    def residual_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """返回所有机制的归一化残差表。"""
        columns = {
            node: mechanism.normalized_residuals(df)
            for node, mechanism in self.mechanisms.items()
        }
        return pd.DataFrame(columns).fillna(0.0)

    def parent_table(self) -> pd.DataFrame:
        """导出 DAG 父节点识别表。"""
        rows = []
        for node in self.graph.nodes:
            parents = list(self.graph.predecessors(node))
            rows.append(
                {
                    "node": node,
                    "parents": ",".join(parents),
                    "n_parents": len(parents),
                    "has_mechanism": node in self.mechanisms,
                }
            )
        return pd.DataFrame(rows)

    def mechanism_table(self) -> pd.DataFrame:
        """导出已拟合机制的结构摘要。"""
        rows = []
        for node, mechanism in self.mechanisms.items():
            rows.append(
                {
                    "node": node,
                    "task": mechanism.task,
                    "parents": ",".join(mechanism.parents),
                    "input_window": mechanism.input_window,
                    "n_features": len(mechanism.feature_columns_),
                    "n_train_samples": mechanism.n_train_samples_,
                    "residual_scale": mechanism.scale_,
                    "equation": mechanism_equation(mechanism),
                }
            )
        return pd.DataFrame(rows)

    def prediction_frames(self, df: pd.DataFrame) -> pd.DataFrame:
        """导出所有机制的预测明细表。"""
        frames = [mechanism.prediction_frame(df) for mechanism in self.mechanisms.values()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mechanism_equation(mechanism: NodeMechanism) -> str:
    """生成可读的结构方程文本。"""
    parent_terms = [f"{parent}(t-0..t-{mechanism.input_window - 1})" for parent in mechanism.parents]
    self_terms = [f"{mechanism.node}(t-1..t-{mechanism.input_window})"]
    rhs = ", ".join([*parent_terms, *self_terms])
    return f"{mechanism.node}(t) = f_{mechanism.node}({rhs}) + epsilon_{mechanism.node}"

"""因果图发现阶段共享的数据结构。"""

from dataclasses import dataclass

import networkx as nx
import pandas as pd


@dataclass
class DiscoveryResult:
    """图发现后端返回的统一结果容器。"""

    graph: nx.DiGraph
    edges: pd.DataFrame
    method: str
    diagnostics: pd.DataFrame | None = None
    raw_edges: pd.DataFrame | None = None

"""因果图结构的物理约束和时间一致性验证。"""

from __future__ import annotations

import re

import networkx as nx
import pandas as pd


SENSOR_PREFIXES = ("AIT", "FIT", "LIT", "DPIT", "PIT", "NIT")
ACTUATOR_PREFIXES = ("MV", "P", "UV")


def graph_structure_compliance(graph: nx.DiGraph, edge_details: pd.DataFrame | None = None) -> dict[str, float]:
    """计算论文 Table 2 风格的 PCC/TCC 指标。

    PCC 是基于变量命名和工艺阶段的轻量物理规则；TCC 优先使用边详情中的 lag，
    如果没有 lag 信息，则认为当前图由滞后发现流程产生，返回 1.0。
    """
    edges = [(str(source), str(target)) for source, target in graph.edges]
    if not edges:
        return {"pcc": 0.0, "tcc": 0.0, "edges_checked": 0.0}
    pcc = sum(is_physically_plausible_edge(source, target) for source, target in edges) / len(edges)
    return {
        "pcc": float(pcc),
        "tcc": float(temporal_consistency(edge_details)),
        "edges_checked": float(len(edges)),
    }


def is_physically_plausible_edge(source: str, target: str) -> bool:
    """用 SWaT 命名规则粗略判断一条边是否符合物理/控制直觉。"""
    if source == target:
        return False
    source_stage = stage_number(source)
    target_stage = stage_number(target)
    source_type = variable_type(source)
    target_type = variable_type(target)

    if source_stage is not None and target_stage is not None and source_stage > target_stage + 1:
        return False
    if source_type == "unknown" or target_type == "unknown":
        return True
    if source_type == "actuator" and target_type == "sensor":
        return True
    if source_type == "sensor" and target_type == "sensor":
        return source_stage is None or target_stage is None or source_stage <= target_stage + 1
    if source_type == "sensor" and target_type == "actuator":
        return source_stage == target_stage
    if source_type == "actuator" and target_type == "actuator":
        return source_stage == target_stage
    return True


def temporal_consistency(edge_details: pd.DataFrame | None) -> float:
    """计算边的时间一致性比例。"""
    if edge_details is None or edge_details.empty:
        return 1.0
    lag_columns = [column for column in edge_details.columns if "lag" in column.lower()]
    if not lag_columns:
        return 1.0
    lag = pd.to_numeric(edge_details[lag_columns[0]], errors="coerce").dropna()
    if lag.empty:
        return 1.0
    return float(lag.ge(0).mean())


def variable_type(name: str) -> str:
    """根据 SWaT 变量名前缀判断传感器/执行器。"""
    normalized = normalize_swat_name(name)
    if normalized.startswith(SENSOR_PREFIXES):
        return "sensor"
    if normalized.startswith(ACTUATOR_PREFIXES):
        return "actuator"
    return "unknown"


def stage_number(name: str) -> int | None:
    """从变量名中提取 SWaT 工艺阶段号。"""
    match = re.search(r"(\d)", normalize_swat_name(name))
    return int(match.group(1)) if match else None


def normalize_swat_name(name: str) -> str:
    """统一 SWaT 变量名格式，去掉连字符和空格。"""
    return str(name).strip().upper().replace("-", "").replace(" ", "")

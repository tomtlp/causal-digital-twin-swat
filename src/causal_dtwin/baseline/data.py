"""LIT101 baseline 的数据加载和上下文构建。

该模块负责把 SWaT 原始 Excel / CSV 转换成后续阶段可直接使用的 DataFrame。
它还会处理 SWaT Excel 的特殊表头、列名前后空格、攻击窗口筛选等细节。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from causal_dtwin.baseline.context import Lit101BaselineContext
from causal_dtwin.data.load_swat import classify_swat_files, discover_swat_files, load_swat_table
from causal_dtwin.data.preprocess import clean_stage1_frame, parse_swat_timestamps
from causal_dtwin.data.split import sequential_train_calibration_split
from causal_dtwin.data.synthetic import generate_lit101_synthetic
from causal_dtwin.graph.causal_graph import build_digraph, load_graph_config
from causal_dtwin.utils.config import load_yaml, project_root_from_config, resolve_project_path
from causal_dtwin.utils.seed import set_seed


def build_lit101_context(config_path: str | Path, force_synthetic: bool = False) -> Lit101BaselineContext:
    """构建 LIT101 baseline 所需的全部共享输入。"""
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    project_root = project_root_from_config(config_path)
    random_seed = int(config.get("experiment", {}).get("random_seed", 42))
    set_seed(random_seed)

    # normal_df 用于学习正常工况机制；attack_df 用于检测和评估。
    normal_df, attack_df, source = load_lit101_frames(config, project_root, force_synthetic=force_synthetic)
    # 只保留配置中关注的攻击编号附近窗口，减少其他攻击对 LIT101 baseline 的干扰。
    attack_df = focus_attack_window(config, project_root, attack_df)
    graph = load_configured_graph(config, project_root)
    variables = all_variables(config)
    target = config["target"]
    feature_columns = prediction_feature_columns(config, graph)
    metadata_columns = metadata_columns_from_config(config)

    # sample_limit 是调试用全局截断；真实实验通常保持为空。
    sample_limit = config.get("data", {}).get("sample_limit")
    if sample_limit:
        normal_df = normal_df.head(int(sample_limit)).copy()
        attack_df = attack_df.head(int(sample_limit)).copy()

    train_fraction = float(config.get("data", {}).get("train_fraction", 0.7))
    # 按时间切分，避免把未来数据泄漏到训练阶段。
    normal_train, normal_calibration = sequential_train_calibration_split(normal_df, train_fraction)
    return Lit101BaselineContext(
        config=config,
        project_root=project_root,
        random_seed=random_seed,
        source=source,
        graph=graph,
        target=target,
        variables=variables,
        feature_columns=feature_columns,
        metadata_columns=metadata_columns,
        normal_df=normal_df,
        attack_df=attack_df,
        normal_train=normal_train,
        normal_calibration=normal_calibration,
    )


def prepare_stage1_dataset(config_path: str | Path, force_synthetic: bool = False) -> dict[str, Path | str]:
    """准备 Stage 1 LIT101 数据，并保存成便于检查的 CSV。"""
    context = build_lit101_context(config_path, force_synthetic=force_synthetic)
    processed_path = resolve_project_path(context.config["data"]["processed_path"], context.project_root)
    processed_path.mkdir(parents=True, exist_ok=True)
    normal_path = processed_path / "stage1_lit101_normal.csv"
    attack_path = processed_path / "stage1_lit101_attack.csv"
    context.normal_df.to_csv(normal_path, index=False)
    context.attack_df.to_csv(attack_path, index=False)
    return {"normal_path": normal_path, "attack_path": attack_path, "source": context.source}


def load_lit101_frames(
    config: dict[str, Any],
    project_root: Path,
    force_synthetic: bool = False,
    variables: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """加载真实 SWaT 数据；找不到数据时可退回合成数据。

    `variables` 允许 Phase II/IV 按当前 DAG 节点读取数据。这样 51 变量图
    可以复用同一套 SWaT 读取逻辑，而不被默认 Stage 1 配置限制在 5 个变量。
    """
    data_cfg = config.get("data", {})
    variables = normalize_variable_list(variables or all_variables(config))
    timestamp_column = data_cfg.get("timestamp_column", "Timestamp")
    label_column = data_cfg.get("label_column", "Normal/Attack")
    # 只读取当前实验需要的列，避免每次把 53 列完整 Excel 全读入内存。
    required_columns = [timestamp_column, label_column, *variables]

    if force_synthetic:
        normal_df, attack_df = synthetic_frames(config, variables=variables)
        return normal_df, attack_df, "synthetic"

    # 优先使用配置中的显式文件；如果为空，再从 raw_path 自动发现。
    normal_files, attack_files = configured_or_discovered_files(config, project_root)
    if not normal_files and not attack_files:
        if bool(data_cfg.get("use_synthetic_if_missing", True)):
            normal_df, attack_df = synthetic_frames(config, variables=variables)
            return normal_df, attack_df, "synthetic"
        raw_path = resolve_project_path(data_cfg.get("raw_path", "data/raw"), project_root)
        raise FileNotFoundError(f"No SWaT files found below {raw_path}")

    normal_frames = [
        clean_stage1_frame(
            load_swat_table(path, required_columns=required_columns, nrows=optional_int(data_cfg.get("normal_sample_limit"))),
            variables=variables,
            timestamp_column=timestamp_column,
            label_column=label_column,
            default_label="Normal",
        )
        for path in normal_files
    ]
    attack_frames = [
        clean_stage1_frame(
            load_swat_table(path, required_columns=required_columns, nrows=optional_int(data_cfg.get("attack_sample_limit"))),
            variables=variables,
            timestamp_column=timestamp_column,
            label_column=label_column,
            default_label="Attack",
        )
        for path in attack_files
    ]

    if normal_frames:
        normal_df = pd.concat(normal_frames, ignore_index=True)
    elif attack_frames:
        combined_attack = pd.concat(attack_frames, ignore_index=True)
        normal_df = combined_attack.loc[combined_attack[label_column].eq("Normal")].copy()
    else:
        normal_df = pd.DataFrame()

    attack_df = pd.concat(attack_frames, ignore_index=True) if attack_frames else normal_df.copy()
    if label_column not in attack_df.columns:
        attack_df[label_column] = "Normal"

    if normal_df.empty:
        raise ValueError("No normal rows available for training.")
    if attack_df.empty:
        raise ValueError("No attack/evaluation rows available.")
    return normal_df.reset_index(drop=True), attack_df.reset_index(drop=True), "real"


def configured_or_discovered_files(config: dict[str, Any], project_root: Path) -> tuple[list[Path], list[Path]]:
    """从配置或数据目录中得到 normal / attack 文件路径。"""
    data_cfg = config.get("data", {})
    normal_files: list[Path] = []
    attack_files: list[Path] = []
    if data_cfg.get("normal_file"):
        normal_files.append(resolve_project_path(data_cfg["normal_file"], project_root))
    if data_cfg.get("attack_file"):
        attack_files.append(resolve_project_path(data_cfg["attack_file"], project_root))
    if normal_files or attack_files:
        return normal_files, attack_files

    raw_path = resolve_project_path(data_cfg.get("raw_path", "data/raw"), project_root)
    normal_files, attack_files, unknown_files = classify_swat_files(discover_swat_files(raw_path))
    if not normal_files and not attack_files and unknown_files:
        attack_files = unknown_files
    return normal_files, attack_files


def focus_attack_window(config: dict[str, Any], project_root: Path, attack_df: pd.DataFrame) -> pd.DataFrame:
    """根据攻击清单筛选本次实验关注的攻击窗口。"""
    attack_cfg = config.get("attack_window", {})
    focus_ids = attack_cfg.get("focus_attack_ids") or []
    list_path = attack_cfg.get("list_path")
    timestamp_column = config.get("data", {}).get("timestamp_column", "Timestamp")
    if not focus_ids or not list_path or timestamp_column not in attack_df.columns:
        return attack_df

    path = resolve_project_path(list_path, project_root)
    if not path.exists():
        return attack_df

    attack_list = pd.read_excel(path)
    attack_list.columns = [str(column).strip() for column in attack_list.columns]
    attack_list = attack_list.loc[attack_list["Attack #"].isin(focus_ids)].copy()
    if attack_list.empty:
        return attack_df

    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    for _, row in attack_list.iterrows():
        start, end = attack_start_end(row["Start Time"], row["End Time"])
        starts.append(start)
        ends.append(end)

    # padding 前段可作为本地 warmup baseline，后段可观察系统恢复。
    before = pd.Timedelta(seconds=int(attack_cfg.get("padding_before_seconds", 0)))
    after = pd.Timedelta(seconds=int(attack_cfg.get("padding_after_seconds", 0)))
    timestamps = parse_swat_timestamps(attack_df[timestamp_column])
    filtered = attack_df.loc[timestamps.between(min(starts) - before, max(ends) + after)].copy()
    return filtered.reset_index(drop=True) if not filtered.empty else attack_df


def synthetic_frames(config: dict[str, Any], variables: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成合成 LIT101 normal / attack 数据，用于没有真实数据时的 smoke test。"""
    synthetic_cfg = config.get("synthetic", {})
    seed = int(config.get("experiment", {}).get("random_seed", 42))
    normal_df, attack_df = generate_lit101_synthetic(
        n_normal=int(synthetic_cfg.get("n_normal", 4000)),
        n_attack=int(synthetic_cfg.get("n_attack", 2200)),
        attack_start=int(synthetic_cfg.get("attack_start", 900)),
        attack_end=int(synthetic_cfg.get("attack_end", 1250)),
        attack_bias=float(synthetic_cfg.get("attack_bias", 160.0)),
        seed=seed,
    )
    variables = normalize_variable_list(variables or all_variables(config))
    if variables:
        normal_df = ensure_synthetic_variables(normal_df, variables)
        attack_df = ensure_synthetic_variables(attack_df, variables)
    return normal_df, attack_df


def optional_int(value: Any) -> int | None:
    """把可选配置值转换为整数。"""
    if value in {None, ""}:
        return None
    return int(value)


def attack_start_end(start_value: Any, end_value: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    """把攻击清单中的开始/结束时间统一转换成完整时间戳。"""
    start = pd.Timestamp(start_value)
    # SWaT 攻击清单里 End Time 有时只有 time，没有 date，需要继承开始日期。
    if hasattr(end_value, "hour") and not hasattr(end_value, "date"):
        end = start.normalize() + pd.Timedelta(hours=end_value.hour, minutes=end_value.minute, seconds=end_value.second)
    else:
        end = pd.Timestamp(end_value)
    if end < start:
        end = end + pd.Timedelta(days=1)
    return start, end


def all_variables(config: dict[str, Any]) -> list[str]:
    """返回当前实验使用的变量列表，并去重保持顺序。"""
    variables = config.get("variables", {})
    result = [*variables.get("sensors", []), *variables.get("actuators", [])]
    return normalize_variable_list(result)


def normalize_variable_list(variables: list[str]) -> list[str]:
    """规范化变量列表，去掉空值并保持首次出现顺序。"""
    return list(dict.fromkeys(str(variable).strip() for variable in variables if str(variable).strip()))


def ensure_synthetic_variables(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """合成 smoke test 中补齐额外变量列。

    真实数据仍然会严格报错；这里只是让测试和 dry-run 可以构造大图形状。
    """
    result = df.copy()
    for variable in variables:
        if variable not in result.columns:
            result[variable] = 0.0
    return result


def metadata_columns_from_config(config: dict[str, Any]) -> list[str]:
    """返回监督学习表中需要保留的元数据列。"""
    data_cfg = config.get("data", {})
    return [data_cfg.get("timestamp_column", "Timestamp"), data_cfg.get("label_column", "Normal/Attack")]


def load_configured_graph(config: dict[str, Any], project_root: Path):
    """加载配置中的手工图或学习图。"""
    graph_path = resolve_project_path(config["graph"]["path"], project_root)
    return build_digraph(load_graph_config(graph_path))


def prediction_feature_columns(config: dict[str, Any], graph) -> list[str]:
    """根据图结构选择 LIT101 预测特征。

    优先使用 target 的图父节点，随后补充其他非 target 变量。
    这样既尊重专家图，又保留 P101/P102 等间接相关执行器。
    """
    target = config["target"]
    variables = all_variables(config)
    graph_parents = [node for node in graph.predecessors(target) if node in variables]
    extras = [variable for variable in variables if variable != target and variable not in graph_parents]
    return [*graph_parents, *extras]

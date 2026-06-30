"""配置文件加载和路径解析工具。"""

from pathlib import Path

import yaml


def load_yaml(path: str | Path) -> dict:
    """读取 YAML 配置文件。"""
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_root_from_config(config_path: str | Path) -> Path:
    """根据配置文件路径推断项目根目录。"""
    return Path(config_path).resolve().parents[1]


def resolve_project_path(path: str | Path, project_root: str | Path) -> Path:
    """把相对路径解析到项目根目录下。"""
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(project_root).resolve() / path

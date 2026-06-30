"""SWaT 原始数据文件加载工具。"""

from pathlib import Path
from collections.abc import Iterable

import pandas as pd
from openpyxl import load_workbook

SUPPORTED_SUFFIXES = {".csv", ".txt", ".xls", ".xlsx"}


def load_swat_table(
    path: str | Path,
    required_columns: Iterable[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """读取一个 SWaT CSV / Excel 文件，并自动识别真实表头行。"""
    path = Path(path)
    usecols = _usecols_filter(required_columns)
    if path.suffix.lower() in {".csv", ".txt"}:
        header_row = _detect_csv_header_row(path)
        try:
            df = pd.read_csv(path, skipinitialspace=True, header=header_row, usecols=usecols, nrows=nrows)
        except UnicodeDecodeError:
            df = pd.read_csv(
                path,
                skipinitialspace=True,
                encoding="latin1",
                header=header_row,
                usecols=usecols,
                nrows=nrows,
            )
        if len(df.columns) == 1 and ";" in str(df.columns[0]):
            df = pd.read_csv(path, sep=";", skipinitialspace=True, header=header_row, usecols=usecols, nrows=nrows)
        return df
    if path.suffix.lower() in {".xls", ".xlsx"}:
        header_row = _detect_excel_header_row(path)
        return pd.read_excel(path, header=header_row, usecols=usecols, nrows=nrows)
    raise ValueError(f"Unsupported SWaT file type: {path.suffix}")


def discover_swat_files(raw_path: str | Path) -> list[Path]:
    """在原始数据目录下递归查找支持的 SWaT 文件。"""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        return []
    return sorted(
        path
        for path in raw_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def classify_swat_files(files: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """根据文件名提示把文件分成 normal / attack / unknown。"""
    normal_files: list[Path] = []
    attack_files: list[Path] = []
    unknown_files: list[Path] = []
    for path in files:
        name = path.name.lower()
        if "attack" in name:
            attack_files.append(path)
        elif "normal" in name:
            normal_files.append(path)
        else:
            unknown_files.append(path)
    return normal_files, attack_files, unknown_files


def _clean_name(value: object) -> str:
    return str(value).strip().lower()


def _usecols_filter(required_columns: Iterable[str] | None):
    if required_columns is None:
        return None
    required = {_clean_name(column) for column in required_columns if column}

    def keep(column: object) -> bool:
        return _clean_name(column) in required

    return keep


def _detect_excel_header_row(path: Path, scan_rows: int = 8) -> int:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        for idx, row in enumerate(sheet.iter_rows(min_row=1, max_row=scan_rows, values_only=True)):
            names = {_clean_name(value) for value in row if value is not None}
            if "timestamp" in names and ("fit101" in names or "lit101" in names):
                return idx
    finally:
        workbook.close()
    return 0


def _detect_csv_header_row(path: Path, scan_rows: int = 8) -> int:
    try:
        preview = pd.read_csv(path, header=None, nrows=scan_rows, skipinitialspace=True)
    except UnicodeDecodeError:
        preview = pd.read_csv(path, header=None, nrows=scan_rows, skipinitialspace=True, encoding="latin1")
    for idx, row in preview.iterrows():
        names = {_clean_name(value) for value in row if pd.notna(value)}
        if "timestamp" in names and ("fit101" in names or "lit101" in names):
            return int(idx)
    return 0

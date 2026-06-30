"""LIT101 复现阶段的报告辅助函数。"""

from pathlib import Path


def write_text_report(output_path: str | Path, lines: list[str]) -> None:
    """写出纯文本实验报告。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

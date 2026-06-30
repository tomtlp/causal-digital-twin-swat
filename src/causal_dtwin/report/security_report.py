"""安全报告生成。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_security_report(
    output_path: str | Path,
    root_causes: pd.DataFrame,
    events: pd.DataFrame,
    recommendations: list[str] | None = None,
) -> None:
    """写出简洁的中文安全报告。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["安全报告", f"异常事件数: {len(events)}"]
    if not root_causes.empty:
        lines.append(f"首要候选根因: {root_causes.iloc[0]['variable']}")
        lines.append("")
        lines.append("根因候选排序:")
        for row in root_causes.head(5).itertuples(index=False):
            lines.append(
                f"- {row.variable}: score={row.score:.6f}, "
                f"causal_effect={getattr(row, 'causal_effect', 0.0):.6f}, "
                f"shapley={getattr(row, 'shapley_value', 0.0):.6f}"
            )
    if recommendations:
        lines.append("")
        lines.append("三步处置建议:")
    for item in recommendations or []:
        lines.append(f"- {item}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

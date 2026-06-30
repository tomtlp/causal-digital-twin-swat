"""用于快速 smoke test 的 SWaT Stage 1 合成数据。"""

import numpy as np
import pandas as pd


def generate_lit101_synthetic(
    n_normal: int = 4000,
    n_attack: int = 2200,
    attack_start: int = 900,
    attack_end: int = 1250,
    attack_bias: float = 160.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成一个小规模、物理关系基本合理的 Stage 1 数据集。

    攻击片段只给 LIT101 注入虚假偏移，执行器和流量信号仍由底层过程控制。
    这样可以在没有真实数据时稳定测试检测和根因定位闭环。
    """
    rng = np.random.default_rng(seed)
    normal = _simulate_stage1(n_normal, rng=rng, attack_slice=None, attack_bias=0.0)
    attack = _simulate_stage1(
        n_attack,
        rng=rng,
        attack_slice=slice(attack_start, attack_end),
        attack_bias=attack_bias,
    )
    normal["Normal/Attack"] = "Normal"
    attack["Normal/Attack"] = "Normal"
    attack.loc[attack.index[attack_start:attack_end], "Normal/Attack"] = "Attack"
    return normal, attack


def _simulate_stage1(
    n_rows: int,
    rng: np.random.Generator,
    attack_slice: slice | None,
    attack_bias: float,
) -> pd.DataFrame:
    level = np.zeros(n_rows, dtype=float)
    fit = np.zeros(n_rows, dtype=float)
    mv101 = np.zeros(n_rows, dtype=float)
    p101 = np.zeros(n_rows, dtype=float)
    p102 = np.zeros(n_rows, dtype=float)

    level[0] = 620.0 + rng.normal(0.0, 4.0)
    for idx in range(1, n_rows):
        previous = level[idx - 1]
        if previous < 520:
            mv101[idx] = 1.0
        elif previous > 800:
            mv101[idx] = 0.0
        else:
            mv101[idx] = mv101[idx - 1] if idx > 1 else 1.0

        p101[idx] = 1.0 if previous > 660 else 0.0
        p102[idx] = 1.0 if previous > 760 and idx % 9 == 0 else 0.0

        inflow = 2.85 * mv101[idx]
        outflow = 2.25 * p101[idx] + 1.15 * p102[idx]
        fit[idx] = max(0.0, 2.6 * mv101[idx] + rng.normal(0.0, 0.06))
        level[idx] = np.clip(previous + inflow - outflow + rng.normal(0.0, 1.2), 250.0, 1000.0)

    lit101 = level + rng.normal(0.0, 2.0, size=n_rows)
    if attack_slice is not None:
        start, stop, step = attack_slice.indices(n_rows)
        attack_index = np.arange(start, stop, step)
        ramp = np.linspace(0.2, 1.0, len(attack_index))
        lit101[attack_index] = lit101[attack_index] + attack_bias * ramp

    timestamps = pd.date_range("2020-01-01", periods=n_rows, freq="s")
    return pd.DataFrame(
        {
            "Timestamp": timestamps,
            "LIT101": lit101,
            "FIT101": fit,
            "MV101": mv101,
            "P101": p101,
            "P102": p102,
        }
    )

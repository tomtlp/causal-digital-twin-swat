"""实验可复现性辅助函数。"""

import random

import numpy as np


def set_seed(seed: int) -> None:
    """设置常用随机种子。"""
    random.seed(seed)
    np.random.seed(seed)

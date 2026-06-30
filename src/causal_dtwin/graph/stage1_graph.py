"""SWaT Stage 1 默认简化因果图。"""

STAGE1_LIT101_NODES = ["LIT101", "FIT101", "MV101", "P101", "P102"]

STAGE1_LIT101_EDGES = [
    ("MV101", "FIT101"),
    ("P101", "FIT101"),
    ("P102", "FIT101"),
    ("FIT101", "LIT101"),
    ("MV101", "LIT101"),
]

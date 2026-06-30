"""反事实防御规划建议。"""


def three_step_defense_plan(root_cause: str) -> list[str]:
    """返回一个简化的 Pearl 三步式反事实处置清单。"""
    return [
        f"溯因：复核 {root_cause} 周围的传感器、执行器和控制逻辑证据。",
        f"行动：模拟 do({root_cause}=normal_baseline)，观察异常分数是否下降。",
        "预测：比较干预前后的 MCAI(t) 和下游机制残差，形成处置优先级。",
    ]

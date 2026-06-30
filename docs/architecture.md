# 代码架构说明

这份文档用于快速理解当前项目的代码组织。项目主线是复现论文中的四阶段因果数字孪生框架，同时保留一个较早的 LIT101 baseline 闭环，方便对照和回退。

## 总体分层

```text
configs/
  swat_stage1_lit101.yaml       # 实验主配置，控制数据、图学习、SCM、验证和监控参数
  swat_stage1_graph.yaml        # Stage 1 手工专家图

scripts/
  learn_stage1_graph.py         # Phase I：5 变量 Stage 1 图学习
  learn_swat51_graph.py         # Phase I：自动识别 51 变量并学习图
  train_stage1_scm.py           # Phase II：训练 SCM
  validate_stage1_scm.py        # Phase III：验证 SCM
  run_causal_monitoring.py      # Phase IV：MCAI 因果监控
  evaluate_swat_attacks.py      # 多攻击批量评估
  run_lit101_pipeline.py        # 早期 LIT101 baseline 一键闭环

src/causal_dtwin/
  data/                         # 数据读取、清洗、时间戳和标签规范化、切分
  discovery/                    # Phase I：TDMI、Local PC、PCMCI、PC、领域约束、PCC/TCC
  scm/                          # Phase II：结构因果模型、节点机制、模型评估、SCM 导出
  validation/                   # Phase III：图结构验证、时间交叉验证、自然实验验证
  monitoring/                   # Phase IV：拓扑加权 MCAI、多尺度投票、do-intervention 根因评分
  evaluation/                   # 检测指标、根因 Top-k/MRR 指标
  report/                       # 中文安全报告和三步处置建议
  graph/                        # 因果图加载和可视化
  twin/                         # 早期数字孪生预测模型和残差计算
  detection/                    # 阈值检测和连续事件合并
  baseline/                     # 早期 LIT101 baseline 的拆分实现
  pipeline/                     # 稳定的一键流程入口
  utils/                        # 配置路径、日志、随机种子
```

## Phase I：因果图发现

主入口：

```text
scripts/learn_stage1_graph.py
scripts/learn_swat51_graph.py
```

核心模块：

```text
discovery/pipeline.py           # 根据配置选择图发现后端
discovery/tdmi.py               # TDMI 风格滞后候选父节点筛选
discovery/local_pc.py           # TDMI + 局部 PC 条件独立检验
discovery/tigramite_pcmci.py    # Tigramite PCMCI 可选后端
discovery/causallearn_pc.py     # causal-learn PC 可选后端
discovery/constraints.py        # required / forbidden / allowed 边约束
discovery/structure_validation.py # PCC/TCC/物理方向一致性验证
```

数据流：

```text
normal 时间序列
-> 滞后变量构造
-> TDMI / Local PC / PCMCI / PC
-> 领域约束修正
-> 导出 learned graph、edges、diagnostics、PCC/TCC/SHD
```

## Phase II：SCM 估计

主入口：

```text
scripts/train_stage1_scm.py
```

核心模块：

```text
scm/estimation.py               # Phase II 编排：读图、切分数据、训练、保存产物
scm/structural_model.py         # StructuralCausalModel
scm/node_model.py               # 单个节点的结构机制 NodeMechanism
scm/estimators.py               # 回归/分类估计器工厂
scm/metrics.py                  # 机制预测指标
scm/visualization.py            # SCM 图和残差图
```

数据流：

```text
learned graph
-> 对每个有父节点的变量识别 PA(Vi)
-> 拟合局部结构机制
-> 估计正常残差尺度
-> 保存 stage1_scm.joblib 和机制报告
```

## Phase III：模型验证

主入口：

```text
scripts/validate_stage1_scm.py
```

核心模块：

```text
validation/phase3.py            # Phase III 编排
validation/temporal_cv.py       # expanding-window 时间交叉验证
validation/intervention_tests.py # 自然实验分数漂移验证
validation/visualization.py     # Phase III 图表
```

验证内容：

```text
图结构验证:
  learned graph vs 手工图，输出 precision / recall / F1 / SHD

时间交叉验证:
  normal 数据按时间切分，验证机制外推能力

自然实验:
  把 LIT101 attack #3 作为自然实验，检查 MCAI 是否升高并形成事件
```

## Phase IV：因果监控和根因定位

主入口：

```text
scripts/run_causal_monitoring.py
scripts/evaluate_swat_attacks.py
```

核心模块：

```text
monitoring/phase4.py            # Phase IV 编排
monitoring/mcai.py              # Eq.(20) 拓扑加权 MCAI 和多尺度 rolling MCAI
monitoring/online_detector.py   # 在线风格监控器
monitoring/visualization.py     # MCAI 曲线和根因排序图
evaluation/root_cause.py        # Top-1/Top-3/Top-5/MRR
report/security_report.py       # 中文安全报告
```

数据流：

```text
stage1_scm.joblib
-> normal calibration 拟合各尺度阈值
-> attack window 计算机制残差
-> Eq.(20) 拓扑加权 MCAI
-> tau=5/10/20 多尺度投票
-> 连续异常事件合并
-> 显式 do(candidate=normal/anomalous) 反事实根因评分
-> Top-k/MRR 和安全报告
```

## 早期 LIT101 Baseline

`baseline/` 和 `pipeline/lit101.py` 是最早跑通 LIT101 检测闭环时留下的实现。它不等同于论文完整 CDT，但适合用于：

```text
1. 快速检查真实 SWaT 数据能否读取；
2. 对照单变量数字孪生 residual detection；
3. 验证 LIT101 根因是否能被基础方法找回。
```

建议后续论文复现主线优先走 `scripts/learn_stage1_graph.py -> train_stage1_scm.py -> validate_stage1_scm.py -> run_causal_monitoring.py`。

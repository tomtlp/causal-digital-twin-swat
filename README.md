# SWaT 因果数字孪生异常检测复现

本项目用于复现论文 **Causal Digital Twins for Cyber-Physical Security: A Framework for Robust Anomaly Detection in Industrial Control Systems** 的核心流程。当前先聚焦 **SWaT Stage 1 / LIT101 attack #3**，目标是把“因果图发现 -> SCM 估计 -> 模型验证 -> 因果监控与根因定位”这条最小闭环跑通，再扩展到 Stage 1 更多变量和 SWaT 全部 51 个变量。

## 当前进度

已跑通的阶段：

```text
Phase I   Causal Graph Discovery
          TDMI 候选筛选 + Local PC 条件独立检验 + 领域约束

Phase II  SCM Estimation
          使用学习图训练 Stage 1 结构因果模型，导出机制表、性能表和残差分布

Phase III Model Validation
          图结构验证 + 时间序列交叉验证 + LIT101 攻击窗口自然实验验证

Phase IV  Real-Time Causal Monitoring
          Eq.(20) 拓扑加权 MCAI、多尺度投票、事件合并、显式 do-intervention 根因评分
```

当前真实数据基线结果：

```text
Phase I learned graph:
  graph: outputs/reports/stage1_learned_graph.yaml
  edge_f1: 0.9091
  shd: 1
  learned extra edge: P101 -> LIT101

Phase II SCM calibration:
  LIT101 <- FIT101, MV101, P101
    r2=0.999991, mae=0.263146, rmse=0.337189
  FIT101 <- MV101, P101, P102
    r2=0.999962, mae=0.002993, rmse=0.007260

Phase III validation, real data, 30000 normal rows:
  graph_precision=0.8333
  graph_recall=1.0000
  graph_f1=0.9091
  shd=1
  natural_experiment_events=1
  natural_experiment_precision=0.9924
  natural_experiment_recall=0.3420
  natural_experiment_f1=0.5087

Phase IV monitoring, loaded model outputs/models/stage1_scm.joblib:
  aggregate=topology
  windows=5/10/20
  threshold_tau5=0.460739
  events=6
  precision=0.8831
  recall=0.9661
  f1=0.9227
  top_root_cause=LIT101
```

这些结果是第一版可复现工程基线，不是论文最终指标。当前检测偏保守，precision 高、recall 还有优化空间，后续可以继续调阈值、机制模型、MCAI 聚合方式和因果图学习策略。

## 数据范围

当前只使用 SWaT Stage 1 的 5 个变量：

```text
传感器:
  LIT101
  FIT101

执行器:
  MV101
  P101
  P102
```

默认关注攻击：

```text
Attack #: 3
Attack Point: LIT-101
Start: 2015-12-28 11:22:00
End:   2015-12-28 11:28:22
Attack: Increase by 1 mm every second
Expected impact: Tank underflow; damage P-101
```

手工专家图位于 `configs/swat_stage1_graph.yaml`，既作为 baseline 图，也作为学习图的结构参考：

```text
MV101  -> FIT101
P101   -> FIT101
P102   -> FIT101
FIT101 -> LIT101
MV101  -> LIT101
```

## 工程结构

更完整的代码架构说明见：

```text
docs/architecture.md
```

```text
configs/
  swat_stage1_lit101.yaml       # LIT101 主配置，含中文参数说明
  swat_stage1_graph.yaml        # Stage 1 手工专家图

src/causal_dtwin/
  baseline/                     # LIT101 baseline 闭环拆分模块
  data/                         # SWaT 数据读取、清洗、切分、合成数据
  discovery/                    # Phase I：因果图发现、领域约束、图比较、导出
  graph/                        # 图加载和可视化
  twin/                         # 数字孪生预测模型和残差
  detection/                    # 阈值检测和异常事件合并
  root_cause/                   # 根因评分
  scm/                          # Phase II：结构因果模型和节点机制
  validation/                   # Phase III：图验证、时间验证、自然实验验证
  monitoring/                   # Phase IV：MCAI 和在线监控
  report/                       # 安全报告和反事实防御建议
  pipeline/                     # 一键实验流程
  utils/                        # 配置、日志、随机种子

scripts/
  learn_stage1_graph.py         # Phase I：学习 Stage 1 因果图
  learn_swat51_graph.py         # Phase I：自动推断并学习 SWaT 51 变量图
  train_stage1_scm.py           # Phase II：训练 Stage 1 SCM
  validate_stage1_scm.py        # Phase III：验证 Stage 1 SCM
  run_causal_monitoring.py      # Phase IV：运行 SCM/MCAI 因果监控
  evaluate_swat_attacks.py      # 批量评估多个 SWaT 攻击窗口
  run_lit101_pipeline.py        # LIT101 baseline 检测和根因定位闭环

outputs/
  models/                       # 模型文件
  figures/                      # 可视化图表
  reports/                      # CSV、JSON、TXT 报告

tests/                          # 单元测试和合成管线测试
```

推荐阅读顺序：

```text
1. configs/swat_stage1_lit101.yaml
2. scripts/learn_stage1_graph.py
3. scripts/train_stage1_scm.py
4. scripts/validate_stage1_scm.py
5. scripts/run_causal_monitoring.py
6. src/causal_dtwin/monitoring/phase4.py
```

## 环境安装

建议使用虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

当前依赖包含 `tigramite` 和 `causal-learn`，后续可用于把 Phase I 从手工约束验证继续推进到更完整的数据驱动因果图学习。

## 数据配置

默认配置假设真实 SWaT 数据位于仓库内：

```text
data/raw/swat/SWaT_Dataset_Normal_v1.xlsx
data/raw/swat/SWaT_Dataset_Attack_v0.xlsx
data/raw/swat/List_of_attacks_Final.xlsx
```

如果你的数据目录不同，修改 `configs/swat_stage1_lit101.yaml` 中的：

```yaml
data:
  normal_file: data/raw/swat/SWaT_Dataset_Normal_v1.xlsx
  attack_file: data/raw/swat/SWaT_Dataset_Attack_v0.xlsx

attack_window:
  list_path: data/raw/swat/List_of_attacks_Final.xlsx
```

大体积 Excel/PDF/PNG 数据文件使用 Git LFS 管理。Linux 环境首次使用时：

```bash
git lfs install
git lfs pull
```

SWaT Excel 有一个特殊点：第 1 行是阶段分组，第 2 行才是真正表头，并且部分列名有前导空格，例如 ` Timestamp`。代码已经在 `src/causal_dtwin/data/load_swat.py` 和 `src/causal_dtwin/data/preprocess.py` 中处理这些细节。

## 运行流程

### 1. Phase I：学习因果图

```powershell
python scripts\learn_stage1_graph.py --config configs\swat_stage1_lit101.yaml --method local_pc
```

主要输出：

```text
outputs/reports/stage1_learned_graph.yaml
outputs/reports/stage1_learned_graph.edges.csv
outputs/reports/stage1_learned_graph.compare.txt
outputs/reports/stage1_learned_graph.diagnostics.csv
outputs/figures/stage1_learned_graph.png
```

当前默认图学习流程：

```text
normal 多变量时间序列
-> 构造滞后变量
-> TDMI / 滞后相关筛选候选父节点
-> Local PC 条件独立检验
-> 应用物理方向、控制逻辑和 required / forbidden 约束
-> 导出 constrained learned graph
```

如果要先把 Phase I 扩展到 SWaT 51 变量，可以运行：

```powershell
python scripts\learn_swat51_graph.py --config configs\swat_stage1_lit101.yaml --rows 50000 --method local_pc --output outputs\reports\swat51_learned_graph.yaml
```

该入口会自动从 SWaT normal 表头识别 51 个传感器/执行器变量，并输出：

```text
outputs/reports/swat51_learned_graph.yaml
outputs/reports/swat51_learned_graph.edges.csv
outputs/reports/swat51_learned_graph.structure_metrics.json
outputs/reports/swat51_learned_graph.png
```

`structure_metrics.json` 包含论文 Table 2 风格的 PCC/TCC；如果传入 `--reference`，还会额外输出 SHD。

默认情况下，51 变量图学习会把配置中的 `required_edges` 注入 learned graph，
用于保留 Stage 1 已知物理边；如需纯数据驱动图，可加：

```powershell
python scripts\learn_swat51_graph.py --skip-required-edges
```

### 2. Phase II：估计 SCM

```powershell
python scripts\train_stage1_scm.py --config configs\swat_stage1_lit101.yaml
```

主要输出：

```text
outputs/models/stage1_scm.joblib
outputs/reports/stage1_scm_parents.csv
outputs/reports/stage1_scm_mechanisms.csv
outputs/reports/stage1_scm_performance.csv
outputs/reports/stage1_scm_noise_summary.csv
outputs/reports/stage1_scm_report.txt
outputs/figures/stage1_scm_graph.png
outputs/figures/stage1_scm_mechanism_performance.png
outputs/figures/stage1_scm_residual_distributions.png
```

运行逻辑：

```text
读取 Phase I 学习图
-> 对每个有父节点的变量识别 PA(Vi)
-> 连续变量拟合回归机制
-> 离散变量拟合分类机制
-> 估计每个机制的正常残差尺度
-> 得到可用于监控的 Structural Causal Model
```

训练 51 变量 SCM：

```powershell
python scripts\train_swat51_scm.py --config configs\swat_stage1_lit101.yaml --graph outputs\reports\swat51_learned_graph.yaml --normal-rows 50000 --scm-rows 50000 --continuous-model ridge
```

输出使用 `swat51_scm` 前缀，避免覆盖 Stage 1 结果：

```text
outputs/models/swat51_scm.joblib
outputs/reports/swat51_scm_report.txt
outputs/reports/swat51_scm_mechanisms.csv
outputs/reports/swat51_scm_performance.csv
```

如果在远程服务器上跑论文级实验，可以去掉采样上限并换回随机森林机制：

```powershell
python scripts\train_swat51_scm.py --all-rows --continuous-model random_forest
```

### 3. Phase III：验证 SCM

```powershell
python scripts\validate_stage1_scm.py --config configs\swat_stage1_lit101.yaml
```

默认使用 `validation.sample_limit: 30000`，这是为了让日常迭代能在几分钟内完成。需要扩大验证数据量时：

```powershell
python scripts\validate_stage1_scm.py --config configs\swat_stage1_lit101.yaml --rows 50000
```

主要输出：

```text
outputs/reports/stage1_phase3_graph_metrics.json
outputs/reports/stage1_phase3_temporal_cv.csv
outputs/reports/stage1_phase3_natural_experiment_scores.csv
outputs/reports/stage1_phase3_natural_experiment_events.csv
outputs/reports/stage1_phase3_natural_experiment_summary.json
outputs/reports/stage1_phase3_validation_report.txt
outputs/figures/stage1_phase3_temporal_cv.png
outputs/figures/stage1_phase3_natural_experiment_mcai.png
```

Phase III 当前包含三类验证：

```text
图结构验证:
  learned graph vs 手工专家图，输出 edge precision / recall / F1 / SHD。

时间序列交叉验证:
  expanding-window temporal split，验证各节点机制在未来时间段上的表现。

自然实验验证:
  把 LIT101 attack #3 窗口看成自然实验，检查 MCAI(t) 是否越过正常阈值并形成事件。
```

### 4. Phase IV：因果监控

```powershell
python scripts\run_causal_monitoring.py --config configs\swat_stage1_lit101.yaml
```

这一阶段默认加载 Phase II 保存的模型：

```text
outputs/models/stage1_scm.joblib
```

如果模型不存在，先运行 Phase II：

```powershell
python scripts\train_stage1_scm.py --config configs\swat_stage1_lit101.yaml
```

也可以允许 Phase IV 在模型缺失时临时重训：

```powershell
python scripts\run_causal_monitoring.py --config configs\swat_stage1_lit101.yaml --retrain-if-missing
```

主要输出：

```text
outputs/reports/stage1_phase4_mcai_scores.csv
outputs/reports/stage1_phase4_mcai_events.csv
outputs/reports/stage1_phase4_root_cause.csv
outputs/reports/stage1_phase4_summary.json
outputs/reports/stage1_phase4_security_report.txt
outputs/figures/stage1_phase4_mcai_stream.png
outputs/figures/stage1_phase4_root_cause.png
```

使用 51 变量 SCM 运行 Phase IV：

```powershell
python scripts\run_swat51_monitoring.py --model outputs\models\swat51_scm.joblib --attack-id 3 --normal-rows 50000 --attack-rows 12000
```

可临时调 MCAI 聚合和投票阈值：

```powershell
python scripts\run_swat51_monitoring.py --model outputs\models\swat51_scm.joblib --attack-id 3 --aggregate max --min-votes 1
```

Phase IV 当前运行逻辑：

```text
加载已训练 SCM
-> 使用 normal calibration 段拟合 MCAI 阈值
-> 对 LIT101 attack #3 窗口逐点计算机制残差
-> 按论文 Eq.(20) 使用因果图 ancestors/descendants 权重聚合 MCAI(t)
-> 按 tau=5/10/20 构造多尺度 MCAI，并用 weighted voting 形成最终告警
-> 阈值检测并合并连续异常事件
-> 用机制残差、下游残差、数值漂移、显式 do(candidate=normal/anomalous) 效应和 Shapley 风格贡献做根因排序
-> 输出中文安全报告和三步处置建议
```

当前 `do` 已经从“残差置零近似”升级为显式变量干预：复制事件窗口，将候选变量分别设为正常基线值和异常值，再用 SCM 重新计算 MCAI 差异。Shapley 仍是基于影响范围的轻量近似，后续可以升级成完整子集采样。

批量评估多个攻击窗口：

```powershell
python scripts\evaluate_swat_attacks.py --config configs\swat_stage1_lit101.yaml --ids 1 2 3
```

输出：

```text
outputs/reports/stage1_phase4_attack_summary.csv
outputs/reports/stage1_phase4_attack_summary.summary.json
```

该汇总表包含 detection precision/recall/F1，以及根因定位 Top-1/Top-3/Top-5/MRR。

### 5. LIT101 baseline 一键闭环

```powershell
python scripts\run_lit101_pipeline.py --config configs\swat_stage1_lit101.yaml
```

这个入口保留了早期 baseline 的检测和根因定位闭环：

```text
build context
-> train twin
-> predict attack window
-> detect anomalies
-> score root causes
-> write artifacts
```

## 快速验证

没有真实数据时可以用合成数据跑 smoke test：

```powershell
python scripts\validate_stage1_scm.py --config configs\swat_stage1_lit101.yaml --synthetic --rows 1200
```

运行测试：

```powershell
python -m pytest
```

当前测试状态：

```text
20 passed
```

## 后续计划

短期优先级：

```text
1. 用 51 变量 learned graph 重新训练 SCM，而不是继续使用 5 变量模型。
2. 批量跑 SWaT attack list 中和当前变量覆盖相关的攻击，形成 Top-k/MRR 表。
3. 为 51 变量专家图补完整物理约束，提升 PCC/TCC 可信度。
4. 将 Shapley 轻量近似升级成采样式 Shapley causal value。
5. 加入论文里的多基线对比和 10 次重复统计置信区间。
```

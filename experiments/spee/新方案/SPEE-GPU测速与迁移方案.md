# XLinear / SPEE GPU 测速与迁移对比方案

本方案用于回答两个问题。新卡能否按现有口径完整训练？它能把剩余全量实验缩短多少？

正式队列按冻结清单继续运行。测速在空闲卡上另建输出目录，保留原版与 SPEE 的同卡配对。测速记录只进入迁移测量表。

## 一、先确认新卡能训练

记录 GPU 型号、显存、驱动、运行时、PyTorch 版本和编号。优先复用当前 Linux 环境中的 Python 3.11、PyTorch 2.6.0+cu124 和依赖版本。新卡需要其他 PyTorch 构建时，记录新环境，并在现有卡上用同一套可用软件栈补测一次。

1. 在指定设备上运行小张量 **FP32 前向、MSE、反向和 Adam 更新**，检查损失及梯度有限、参数发生改变。
2. 用 ETTh1 的原版和 SPEE 跑真实窗口短测，检查 MS 的单目标输出和 M 的多目标输出形状。
3. 用 Traffic M 与 PEMS07 PatchTST 核对高负载显存和算子。保留原有效 batch、微批、激活重算或分块口径。

PyTorch 在 CUDA 和 ROCm 上都通过 `torch.cuda` 设备接口工作。其他厂商后端需要先核验训练算子和运行器适配。推理接口可用时，仍需完成这三道训练检查，才能给出训练工期。

## 二、采样配置和测量口径

测速配置以同目录脚本使用的冻结清单为准。每个 XLinear 配置运行原版和 SPEE，使用种子 2025、相同的数据窗口与训练形状。报告绝对耗时、相对速度及峰值显存。

| 工作负载 | 选用的覆盖点 | 用途 |
|---|---|---|
| ETTh1 MS / M | 96→96 | 硬件校验、较短任务的固定开销 |
| Weather M | 长回看配置 | 回看加长时的内存与吞吐 |
| DO425012 MS | 应用数据中的外生通道 | 外生统计量、较多窗口 |
| Electricity MS / M | 公开主表及高维 M 长步长 | 常规高负载和多目标 |
| Traffic MS / M | MS 96→720、M 96→336/720 | SPEE 统计支路和关键耗时配置 |
| PEMS03 / PEMS07 MS | 交通数据及微批路径 | 高维输入与恢复状态负担 |
| 外部对照 | TimeMixer、TimeXer、PatchTST | 容易影响整机完工时间的工作负载 |

用作者加载器核对数据 SHA-256、时间切分、训练批数和有效 batch。固定 FP32，关闭 TF32，保持窗口抽样、梯度累积和 Adam 配置一致。分别记录 eager、CUDA Graph、分块或重算路径。同一张对比表中的两张卡应采用同一执行路径。

一次优化器更新包含取批、前向、MSE、反向和 Adam。先预热，再同步设备测量多个区间，报告中位数和波动。将纯训练更新、验证、数据初始化和轮次恢复文件写入分开记录。指标的主要单位为 **ms/更新、更新/秒、秒/轮和 MiB**。同一模型若需要磁盘传输或重排数据，也单独计时。

## 三、当前设备的实测参照

以下条目来自 2026 年 12 月 8 日已核验的集群结果。它们是正式训练或早停运行的端到端耗时，适合校准工期。对比纯每步速度时，用脚本在现有卡和新卡做同一套短测。两个口径分别汇报。

| 现有卡 | 任务 | 范围 | 原版 | SPEE |
|---|---|---|---:|---:|
| RTX 3070 | Traffic MS 96→720 | 3 种子，30 轮平均 | 302.85 秒 | 352.69 秒 |
| RTX 3070 | Traffic M 96→96 | 3 种子，30 轮平均 | 1,437.04 秒 | 1,453.74 秒 |
| RTX 3070 | Electricity M 96→720 | 3 种子，30 轮平均 | 1,296.27 秒 | 1,310.56 秒 |
| RTX 4090 | Traffic M 96→336 | 3 种子，30 轮平均 | 526.75 秒 | 538.35 秒 |
| RTX 4090 | Traffic M 96→720 | 3 种子，30 轮平均 | 625.74 秒 | 636.86 秒 |

外部代表记录同样保留。RTX 3070 上图 3 的 Electricity M TimeXer 在第 20 轮早停，全程约 138 分钟。RTX 4090 上相同图的 PatchTST 跑 23 轮，全程约 68 分钟。PEMS07 的四条 PatchTST 记录合计约 87 分钟。

## 四、如何换算剩余工期

每个未完成配置分别估算。批数使用冻结数据和加载器的实测或核验值。训练轮数按类别取值，固定预算三种子用冻结的最大轮数，论文对齐组用同配方历史早停轮次作为中值、最大轮数作为上界。

```text
单轮耗时 ≈ 训练批数 × 每次更新耗时
         + 验证批数 × 每批验证耗时
         + 调度与恢复文件写入耗时

单次任务 ≈ 初始化耗时 + 训练轮数 × 单轮耗时
         + 最终测试、权重落盘和所需预测保存耗时

多卡完工 ≈ 各卡分配任务耗时之和中的最大值 + 最终同步核验耗时
```

每一类任务用同类测量估算。卡间提速倍数按同配置的 `现有卡耗时 / 新卡耗时` 计算。外部精度、独立测速和 XLinear 训练分别建模。对照组整组分配，已经开始并留下结果的场景保留在原设备。已核验完成的任务在估算中从剩余量扣除。

在同一份剩余快照上比较候选卡单跑与当前三卡并行的工期。对缺少实测的后端或工作负载标记覆盖缺口，同时报告区间与实测覆盖比例。

## 五、执行命令

从 GitHub 分支检出后，在 `experiments/spee/` 准备工作区。把同一份已授权数据快照放到新卡所在机器可读的目录，并保留清单里的相对路径。每个命令的输出文件名对应一张卡和一次测量。

```bash
python -B prepare_workspace.py --input-root /path/to/verified-inputs
python -B prepare_workspace.py --check
python -B 新方案/runner/migration/benchmark.py --device cuda:0 \
  --workload etth1-ms etth1-m \
  --output 新方案/results/migration/newcard-light.json
```

轻量验收之后做分层测速。对有 CUDA Graph 的正式配置，XLinear 测速脚本会标记 eager 短测和正式执行路径的差异。需要同口径工期时，先用短测检查硬件差异，再用下方原训练入口补测。

```bash
python -B 新方案/runner/migration/benchmark.py --device cuda:0 \
  --workload etth1-ms etth1-m weather-long realworld-ms electricity-ms \
    traffic-ms electricity-m traffic-m336 traffic-m720 pems03-ms pems07-ms \
  --output 新方案/results/migration/newcard-xlinear.json
python -B 新方案/runner/migration/benchmark_external.py --plan
python -B 新方案/runner/migration/benchmark_external.py --device cuda:0 \
  --execution frozen --output 新方案/results/migration/newcard-external.json
```

外部短测对同一配方重复有限批训练，从长、短两组的耗时差估计每次更新，用相同数量的验证与测试批记录评估成本。若两卡都要用 eager，可在两边设 `--execution eager` 并把这个结果单列。用 `--workload` 可先测 `ext-patchtst-heavy` 和 `ext-timemixer-wide`。

在确认所选卡空闲后，也可以给下列命令显式设置 `CUDA_VISIBLE_DEVICES`，用实际作者采样器跑一轮高维 MS。留在独立的迁移目录内核查逐轮耗时、完整验证及测试开销。命令在 CUDA 上沿用原生 Graph 路径。

```bash
CUDA_VISIBLE_DEVICES=0 python -B 新方案/runner/run_spee.py \
  --repo 新方案/repository --data-root xian/work/dl12-data/dataset \
  --pems-root xian/work/dl-full-data/PEMS --group table23 \
  --datasets traffic --input-lengths 96 --horizons 720 --models XLinear \
  --methods original spee --protocol controlled --seeds 2025 --device cuda \
  --max-epochs 1 --ms-efficient-channel-gate --save-checkpoint --resume-epochs \
  --output 新方案/results/migration/newcard-traffic-ms-full-epoch
```

工期估算工具接受同一张候选卡上的 XLinear 和外部短测结果。仓库中的 `current-reference.json` 是当前留存回执生成的工期快照。开始实际迁移前，在原实验工作区导出更新的快照，并把它带到测速机器。

```bash
python -B 新方案/runner/migration/estimate.py --export-snapshot 新方案/results/migration/remaining.json

python -B 新方案/runner/migration/estimate.py \
  --snapshot 新方案/runner/migration/current-reference.json \
  --benchmark 新方案/results/migration/newcard-xlinear.json \
    新方案/results/migration/newcard-external.json
```

完成同一套现有卡短测后，可用 `--reference-benchmark` 加入现有卡的 JSON。看报告中的执行路径一致性和剩余任务覆盖范围，再用低、中、高三个估算区间安排迁移。复算时替换为刚导出的剩余快照。

## 六、迁移验收

- 新卡完成能力检查和真实窗口短测，外部基线通过所需算子的训练检查。
- 同配置新老卡均保存训练更新数、每轮耗时、峰值显存、验证 MSE 和权重。与现有曲线对比时记录可见的精度差。
- 用候选卡和现有卡各跑一个代表配置的完整论文协议。先确认数据哈希、切分、有效批量和验证选权重规则，再决定是否迁移后续整组。
- 选择能覆盖剩余任务关键负载且缩短预计完工时间的方案。遇到显存约束后，另测保持同一有效 batch 的执行设置并记录两张卡各自可跑的条件。
- 继续保留完整清单、原版与 SPEE 的三种子原始值、消融、日志、权重及图表。迁移时刷新剩余快照和设备分配。

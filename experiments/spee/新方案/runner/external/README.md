# 外部基线复跑与覆盖核对

从工作区根目录执行。入口复用已有基线代码、固定上游提交和依赖；`xian` 只作为输入，显式输出必须位于 `新方案` 下。原文未公开逐项比较模型配置。本地使用上游实现、已发布配置与 XLinear 数据协议重建，论文引用值与本地测量分别记录。

```powershell
$reproPy = (Resolve-Path 'xian/work/xenv/Scripts/python.exe').Path
$external = '新方案/runner/external/run_comparators.py'

& $reproPy -B $external audit --output '新方案/reports/external-audit'
& $reproPy -B $external run --output '新方案/results/external/figure4-accuracy' --group figure4-accuracy --device cpu --plan
& $reproPy -B $external run --output '新方案/results/external/figure4-profile' --group figure4 --device cpu --plan
```

已核实的归档外部实测为 Table 3 的 55/60。其中 DO425012 MS 96→96 的三种方法都已完成，缺项为 PatchTST 的 GTDN 720 步及 GTDS 四个步长。Table 2 要复跑的 TimeMixer 0/28，另有 224 行文献参考。Table 5 实测 0/32。Figure 4 的准确度和独立测速分别是 0/8。Figure 1、3、5、8 当前分别是 0/28、0/5、0/2、0/35。每次审计从终态日志重新统计，保留失败、未完成、文献参考和完整实测各自的状态。导出 TSV 包含匹配模式、窗口长度、预测长度、种子、批大小、数据散列和配置出处。

GPU 调度时可运行下面的分组。Figure 4 的两组均用 Weather M 96→96、batch 128。准确度组执行完整训练，测速组用 eager、10 次预热和 100 个完整 batch 计时。测速条件不变更 batch 或使用梯度累积。

```powershell
& $reproPy -B $external run --output '新方案/results/external/figure4-accuracy' --group figure4-accuracy --device cuda --continue-on-error
& $reproPy -B $external run --output '新方案/results/external/figure4-profile' --group figure4 --device cuda --continue-on-error
& $reproPy -B $external run --output '新方案/results/external/table3-retry' --group table3 --datasets gtd_n --models PatchTST --horizons 720 --device cuda --patch-token-chunk 512 --patch-target-eval
& $reproPy -B $external run --output '新方案/results/external/table3-retry' --group table3 --datasets gtd_s --models PatchTST --device cuda --patch-token-chunk 512 --patch-target-eval --continue-on-error
& $reproPy -B $external run --output '新方案/results/external/table2' --group table2 --device cuda --cuda-graph --continue-on-error
& $reproPy -B $external run --output '新方案/results/external/table5-timexer' --group table5 --models TimeXer --device cuda --cuda-graph --continue-on-error
& $reproPy -B $external run --output '新方案/results/external/table5-patchtst' --group table5 --models PatchTST --device cuda --patch-token-chunk 512 --patch-target-eval --continue-on-error
& $reproPy -B $external audit --output '新方案/reports/external-audit'
```

可以用 `--datasets`、`--models`、`--horizons` 和 `--input-lengths` 单独调度某项。命令加 `--plan` 只验证数据路径和解析后的配置。B128 准确度中的 PatchTST 如遇显存限制，可以单独选 `--models PatchTST --patch-token-chunk 512` 并记录不同执行方式。PEMS03 H96 的单项复跑可以额外请求 `--prediction-indices 2240 4160`，用于重建图 5。图 3 的五个比较模型在 `--group figure3 --prediction-indices 0` 下导出各自轨迹。使用新输出目录保留不同运行协议的证据。

## SPEE 报表

```powershell
& $reproPy -B '新方案/runner/plot_spee.py' --logs '新方案/results' --output '新方案/reports/spee'
```

脚本递归读取 ETTh1、ETTh2、DO425012 的 MS 96→96 日志和原论文分数，排除验收、截短与 smoke 日志。逐轮曲线可显示尚未结束的实验。统计表和测试图只读取完整结果，按种子及相同数据、配方、硬件、训练和测试窗口匹配。单颗种子显示分数，样本标准差留空。可用批次包括原版、SPEE、DO425012 的统计量消融及外生归一化对照。状态 JSON 标明本次生成图及缺少配对证据的条件。

## 论文示例轨迹与门控

```powershell
& $reproPy -B '新方案/runner/plot_paper_examples.py' --output '新方案/reports/paper-examples'
```

图 3 用 Electricity M 测试窗 0，图 5 用 PEMS03 MS 测试窗 4160（上）、2240（下）。实线和虚线读取完整日志对应的 `.predictions.npz`，点线是论文 PDF 的数字化近似。图 5 将历史和当前批大小的证据分别标注为 B4、B32。图 6 从已完成的 DE MS 168→24 checkpoint 在 CPU 上重算测试窗 1680 的 TGM 与 VGM Sigmoid 输出，并核对该窗已保存的预测。论文的历史 checkpoint 未公开，因此热图展示同一窗口上的本地模型。没有匹配产物时，`paper-example-status.json` 记录缺项。三个图的门控或预测示例不用于替代论文表格的全测试集指标。

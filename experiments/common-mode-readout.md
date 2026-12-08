# XLinear 共同波动预测头

从每个传感器扣掉只用训练期拟合的每周同一小时平均值，在剩下的序列中用主成分分析提取八个正交方向。每个方向的岭回归用过去 96 小时独立预测其强度，加回已知预测时刻对应的每周均值。设八个方向组成矩阵 \(Q\)，在各将来时刻，利用早段验证拟合的混合系数 \(\lambda_h\) 将独立预测 \(\hat z_h\) 写回原版预测 \(\hat y_h\)。

\[
\hat y_h^* = \hat y_h + \lambda_h Q (\hat z_h-Q^\top\hat y_h), \qquad 0\le\lambda_h\le1.
\]

这里的方向是统计组合。推理时使用训练期保存的矩阵、原版输出、过去观测和起报时间。该读出可接拆分或分块推理。[推理实现](../project/xlinear_common_mode_readout.py) · [独立前向和未来值扰动核验](artifacts/common-mode/xlinear-common-mode-readout-verification.json)

## 最终时间段结果

| 数据 | 窗口数 | 原版 MSE／MAE | 新版 MSE／MAE | 相对本实验 MSE 最低对照 |
| --- | ---: | ---: | ---: | --- |
| [Traffic 96](artifacts/common-mode/xlinear-traffic-reconcile-96-confirmation.json) | 3,413 | 0.457347／0.305333 | 0.437077／0.293330 | MSE 降 2.05%，分块配对 95% 区间排除零 |
| [Traffic 336](artifacts/common-mode/xlinear-traffic-reconcile-336-confirmation.json) | 3,173 | 0.486749／0.316728 | 0.461965／0.302343 | MSE 降 2.33%，分块配对 95% 区间排除零 |
| [Electricity 96](artifacts/common-mode/xlinear-electricity-reconcile-96-confirmation.json) | 5,165 | 0.146700／0.243362 | 0.144264／0.240699 | MSE 降 0.71%，分块配对 95% 区间跨零 |

Traffic 96 和 Electricity 96 用种子 2025、2026、2027。Traffic 336 用种子 2028、2026、2027。均按 70%／10%／20% 划分时间，测试用标准化数据上的 FP32，关闭 TF32。校正比较包括原版、同一分解下仅用周模板、直接预测主成分和等秩随机分组。测试分区曾用于此前的课程探索，当前方法的秩、拟合规则和对照在本轮测试评分前固定。历史周同期校正可以使用最长 192 小时的观测，已报告更低的 Traffic 96 整体误差。这一节的降幅以本实验各个对照为准。[历史周同期校正](artifacts/traffic-weekly-analogs-results.json)

Electricity 的末尾 125 个起报窗口出现了明显不同的误差分布。独立预测头在八个模式里的 MSE 比原版高约 38%，实际校正新增平方误差的约 87% 来自头两个方向。前段拟合的混合权重为 0.70–0.95，允许读取尾段真值的事后诊断只有 0–0.13。这个权重只用于回顾误差，预测时未使用。[迁移诊断](artifacts/common-mode/xlinear-electricity-transfer-diagnostic.json)

## 复跑

使用实验总览的同级工作目录布局。`WORK` 下保留一个名为 `XLinear-course-reproduction` 的本仓库检出，再将 `experiments/scripts/` 里的 Python 文件复制到 `WORK`。在 `WORK` 执行以下命令，环境需要 CUDA 版 PyTorch、NumPy、pandas 和 scikit-learn。本轮使用 RTX 4060 Laptop、PyTorch 2.11.0+cu128。

- 将 [Traffic CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/traffic/traffic.csv) 放到 `WORK/traffic-tslib.download`。SHA-256 为 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`。
- 将 [Electricity CSV](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a/electricity/electricity.csv) 放到 `WORK/electricity-analog/electricity.csv`。SHA-256 为 `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`。
- 权重也可以用此前实验同配方生成的 checkpoint。96 步 Traffic 放到 `WORK/traffic-main-innovation/seed-<seed>.pt`，336 步种子 2028 放到 `WORK/traffic-336-seed-2028/seed-2028.pt`，种子 2026、2027 放到 `WORK/traffic-reconciliation-336/seed-<seed>.pt`，Electricity 放到 `WORK/electricity-analog/seed-<seed>-lookback-96.pt`。

```powershell
New-Item -ItemType Directory -Force ../outputs
python XLinear-course-reproduction/project/traffic_inference.py --data traffic-tslib.download --output traffic-main-innovation --epochs 3 --seeds 2025 2026 2027
python run_traffic_336_train.py
python train_xlinear_reconcile_336_baselines.py --seeds 2026 2027
python train_electricity_analogs.py --seeds 2025 2026 2027

python probe_xlinear_traffic_reconcile.py --horizons 96 336
python probe_xlinear_traffic_reconcile.py --horizons 96 336 --test
python summarize_xlinear_reconciliation.py --horizon 96
python summarize_xlinear_reconciliation.py --horizon 336
python probe_xlinear_traffic_reconcile.py --domain electricity --horizons 96
python probe_xlinear_traffic_reconcile.py --domain electricity --horizons 96 --test
python summarize_xlinear_reconciliation.py --domain electricity --horizon 96
python verify_xlinear_reconcile_readout.py
```

探测脚本在同一配置至少两颗种子通过验证阈值时才执行最终评分。[逐种子结果包](artifacts/common-mode/per-seed-results.zip)包含逐起报点的配对误差与各变量误差，模型训练会生成 checkpoint。

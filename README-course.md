# XLinear 课程复现与门控压缩

本仓库以 Chen、Jin、Huang、Feng 的 **XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs** 为底座。论文于 2026 年 3 月 14 日发表于 AAAI-26 正式技术轨，40(24), 20325–20335。复现目标为表 2 的 ETTh1 和 ETTh2，MS，96 小时历史到 96 小时预测。

[论文出版记录](https://doi.org/10.1609/aaai.v40i24.39121) · [作者仓库](https://github.com/Zaiwen/XLinear) · [论文表 2](https://ojs.aaai.org/index.php/AAAI/article/download/39121/43083#page=5) · [CCF 会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)

## Git 来源

- 原作者仓库为 `https://github.com/Zaiwen/XLinear.git`，可按首页说明添加 `upstream` 远程。官方提交为 `8398e656e945da84a79e8b2f64af8f3f68842e19`，提交已保留在 `.git` 中。
- 作者的模型、数据加载器、训练入口和 Bash 文件按该提交保存。新增命令位于 `project/`。`git diff 8398e65 HEAD` 可审查课程改动。
- 课程 ZIP 中的 `logs/` 和 `reports/` 与 `repository/` 同级。此 GitHub 仓库提供用于重跑的源代码和命令。每次新运行都可改用新的日志目录。作者入口按模型 ID 命名 checkpoint，连续复跑同一配置会覆盖其旧 checkpoint。若需做 `eval`，可在跑下一颗种子前复核当前权重。压缩包归档逐轮日志与结果，运行时生成权重。

## 安装

确认 `nvidia-smi` 能看到单卡，然后用 Python 3.11 创建环境。示例为 PowerShell，从本仓库根目录运行。

```powershell
py -3.11 -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $projectPython -m pip install -r requirements.txt
& $projectPython -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
& $projectPython project/get_data.py
```

实际单卡环境为 RTX 3060 Laptop 6 GB、驱动 595.71、CUDA runtime 12.4、Python 3.11.16 和 PyTorch 2.6.0+cu124。固定的完整版本见 [`project/requirements-cuda.txt`](project/requirements-cuda.txt)。如果已经用 `uv`，可使用 `uv pip install --python .venv/Scripts/python.exe -r requirements.txt --index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match`。

取数脚本需 `curl`，从 ETT 的固定 Git 提交 `1d16c8f4f943005d613b5bc962e9eeb06058cf07` 取两个原始 CSV，逐个校验 SHA-256。数据由 Zhou 等发布，来源及署名见 [ETDataset](https://github.com/zhouhaoyi/ETDataset)，原始发布采用 [CC BY-ND 4.0](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/LICENSE)。训练拟合范围及窗口数见复现报告。

## 复现表 2

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONUTF8 = '1'
foreach ($dataset in 'ETTh1', 'ETTh2') {
    foreach ($seed in 2025, 2026, 2027) {
        & $projectPython project/official.py $dataset --seed $seed --log "run-logs/official-$dataset-$seed-cuda.log"
        if ($LASTEXITCODE) { throw 'Official run failed' }
    }
}
```

`official.py` 读取作者 `script/forcast_exogenous/*_ms.sh` 第一条 96→96 命令并传给 `run_longExp.py`。默认 `--workers 0` 用于 Windows。第一行记录实际参数。每颗种子用验证 MSE 选 checkpoint。另有先行 CPU 试跑和后续单因素诊断。

## 固定预算对照与改进

```powershell
foreach ($dataset in 'ETTh1', 'ETTh2') {
    & $projectPython project/controlled.py --dataset $dataset --output run-logs/controlled
    if ($LASTEXITCODE) { throw 'Controlled run failed' }
}
& $projectPython project/summarize.py --logs run-logs --figures run-figures
```

默认配置每站点执行 XLinear 原版、转置共享、等参窄门控、DLinear (OT) 和季节朴素法，种子为 2025/2026/2027。有训练的组每种子执行固定 30 轮、7920 次更新。验证窗口和训练顺序各自使用固定随机流。受控组在 CUDA 默认使用 CUDA Graph 与 fused Adam，可用 `--no-cuda-graph` 切到 eager 模式。另可用 `--device cpu` 试跑，汇总时需 `--device cpu` 并让日志文件名反映 CPU。受控运行使用与作者一致的切分和度量，调整了批次执行实现和训练预算截点。

JSONL 中 `epoch` 行记录每轮损失、验证 MSE/MAE、LR、累计更新数，末行记录 checkpoint 轮次、测试指标、参数和资源。`summarize.py` 只使用完整的末行。SD 为种子间的样本标准差，图上差值按同种子配对。

## RQ5 敏感性

GPU 比较原版 FP32 与作者 AMP。CPU 上有同种子对照，比较输入分位数截断、学习率翻倍、截短 epoch 和完整测试末尾窗口。

```powershell
& $projectPython -u project/diagnostics.py amp
$env:CUDA_VISIBLE_DEVICES = '-1'
& $projectPython project/official.py ETTh1 --seed 2025 --log run-logs/official-ETTh1-cpu-smoke.log
& $projectPython -u project/diagnostics.py clip
& $projectPython -u project/diagnostics.py lr
& $projectPython -u project/diagnostics.py short --epochs 2
& $projectPython -u project/diagnostics.py short --epochs 3
& $projectPython -u project/diagnostics.py short
$checkpoint = Get-ChildItem checkpoints -Recurse -Filter checkpoint.pth |
    Where-Object { $_.Directory.Name -like 'ETTh1_96_96_XLinear_ETTh1*' } |
    Select-Object -First 1
& $projectPython -u project/diagnostics.py eval --checkpoint $checkpoint.FullName
Remove-Item Env:CUDA_VISIBLE_DEVICES
```

归档的 CPU 诊断采用 Python 3.13.13 / Torch 2.11.0+cpu，详细环境在报告中。命令同样可在上述 3.11 环境以 CPU 模式跑通，软件差异会改变级别很小的数值。请用单独日志保留各环境结果。

## 其他两篇候选

- Zhongde An 等。*FreDN: Spectral Disentanglement for Time Series Forecasting via Learnable Frequency Decomposition*。AAAI-26，19623–19631。核验克隆 `cc0b87c818a5ad96b2664957fc2cb1c1e518589d`。[出版记录](https://doi.org/10.1609/aaai.v40i24.39042) · [官方代码](https://github.com/An-z-d/FreDN)
- Xiangfei Qiu 等。*DAG: A Dual Correlation Network for Time Series Forecasting with Exogenous Variables*。ICML 2026，PMLR 306，102439–102458。核验克隆 `0758990e2c73bb54138ea3e7b11a35cbc5476bcc`。[会议论文集](https://proceedings.mlr.press/v306/qiu26x.html) · [官方代码](https://github.com/decisionintelligence/DAG)

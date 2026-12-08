# XLinear SPEE 实验

SPEE 为每路历史源计算逐窗归一化前的均值和对数标准差，并把一个零初始化的无偏置投影加到 VGM 的源嵌入。MS 排除末列目标统计，M 保持 TGM 的原嵌入并只增强 VGM 源，GT 有单独适配。模型提交为 `f4fd11240cfa6002e38751c20f63082f3e701e29`。配方来源为作者提交 `8398e656e945da84a79e8b2f64af8f3f68842e19`。

## 运行与证据

- `repository/` 是独立课程 Git 副本，保留作者上游远程。
- `runner/campaign_manifest.json` 冻结 209 个核心配置、2 个图表附加配置，以及 1,588 条训练任务。
- `results/acceptance/` 是接线验收。每条只跑一轮，保留预测与权重，全文统计排除这些产物。
- `results/mechanism/` 是三种子的合成机制与安慰剂试验。它验证模型能否使用外生窗口水平。
- `results/xlinear/` 是正式训练日志、验证最优权重及指定窗口预测。原版归档只在验证通过后标为复用来源。
- `results/supervisor/` 有续跑进程、阶段和错误记录。用同一个单卡互斥锁串行运行训练、性能测量和外部对照。
- `reports/paper-tables/table-1-data.csv` 记录 17 份实测数据文件、采样间隔和时序切分。`controlled-full-series.csv` 按配置记录三种子配对。
- `reports/delivery-status.json` 记录实测、归档复用和缺项。`results/campaign.jsonl` 追加记录当前训练的启动和终态。

现有 CSV/NPZ 和 Python 环境从同级 `xian` 只读访问。Windows 已归档环境使用 Python 3.11.16、PyTorch 2.6.0+cu124、RTX 3060 Laptop 6 GB。运行从本目录开始：

```powershell
$speePy = (Resolve-Path -LiteralPath '../xian/work/xenv/Scripts/python.exe').Path
& $speePy -B 'runner/campaign.py' status --phase pilot
& $speePy -B 'runner/campaign.py' status --require-complete
& $speePy -B 'runner/profile_spee.py' status --require-complete
& $speePy -B 'runner/verify_delivery.py' --refresh --require-complete
```

恢复时，确认当前队列退出后，可使用 `runner/campaign.py run --phase all --continue-on-error`。有 GPU 内存证据时，`set-fallback` 为整个配置统一降低执行微批。方法与种子的原有效批量、更新数和数据范围保持一致。不同执行条件的旧结果保留供排查，并重新核验配对。

配对结论使用完整的三颗种子、同预算和同测试窗。原版早停、固定预算原版、SPEE 与消融各自记录。只有量化收据及所需图表产物核验齐全，才算完成整个范围。

## 三机运行与中断恢复

分片由 `runner/cluster/shards.json` 冻结。同一配置的原版、SPEE、种子和消融固定在同一张卡。备机优先做 PEMS07 PatchTST 和 Traffic M 的 336、720 步，并在同一张 4090 上完成论文的性能比较。三机使用一致的 Linux Python 3.11.15、PyTorch 2.6.0+cu124、同一份数据和配方指纹。

从「新方案」目录执行下列命令。控制程序通过隐藏输入读取登录凭据，远端队列独立于 SSH 会话运行。

```powershell
python -B -u -X utf8 runner/cluster/control.py status
python -B -u -X utf8 runner/cluster/control.py start --nodes edge-b
python -B -u -X utf8 runner/cluster/control.py monitor
```

- 仅同步回执和产物时，运行 `control.py sync`。原始集群回执及摘要存于 `.cluster/incoming`，核验后的结果写入 `results`。传输可重复执行。
- 某台机器重启后，对该节点重新执行 `start` 即可恢复。队列先核对分片、GPU UUID 和已完成回执。没有终态收据的 XLinear 和 eager 外部训练，从最近完整保存的轮次恢复模型、Adam、调度器及随机状态。故障落在轮内时重跑该轮。
- 需要主动暂停时，用 `control.py pause --nodes edge-a edge-b backup`。控制器只向核验过身份的本次远端队列进程组发停止信号，下一次 `start` 再接续。
- CUDA Graph 外部准确度任务和独立测速保留整项重跑机制。已核验任务在任何恢复路径中均跳过。
- `results/cluster/control/` 有节点状态和同步情况。全量状态由 `verify_delivery.py --refresh --require-complete` 单独核验。

# XLinear SPEE 复现实验

本工作区位于课程仓库的 `experiments/spee/`。[研究计划与实施方案](新方案/XLinear-SPEE研究计划与实施方案.pdf)描述 SPEE 的结构、对照和评估。`新方案/runner/campaign_manifest.json` 固定训练配置、配方散列、数据路径与散列。`新方案/runner/cluster/shards.reference.json` 保存此前的调度方案，新的工作区根据已有收据生成自己的任务分片。

[edge-a 和 edge-b 的历史部署源码](deployments/README.md)保存两台节点实际运行版本的差异与源码摘要。

## 获取数据和检出源码

从包含本目录的课程分支检出代码，在 `experiments/spee/` 中运行以下命令。使用 Python 3.11 和 Git。

```bash
python -B prepare_workspace.py --input-root /path/to/verified-inputs
python -B prepare_workspace.py --check
```

`--input-root` 指向已有的授权数据目录，保留清单中的相对路径，例如 `xian/work/dl12-data/dataset/ETTh1.csv` 和 `xian/work/dl-full-data/PEMS/PEMS03.npz`。运行入口按 SHA-256 校验原始字节。CSV 的换行和编码也参与散列校验。可先从两个固定来源核对 ETTh1 和 ETTh2，其他数据按清单从各发布方或已有实验归档取得。首先准备数据，再进入训练。 [ETT 数据快照](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small)

准备脚本从外层课程仓库取得固定 XLinear SPEE 和原始课程提交。它另外检出三个比较实现，各源码在自己的 Git 工作树中保留上游许可。离线安装可使用 `--course-source` 指向含两个课程提交的本地 Git 仓库，并用 `--source-cache` 指向含以下三个现成仓库的目录。 [Time-Series-Library](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) [RTSF](https://github.com/plumprc/RTSF/tree/0fec00104f754f4fbf795b9b4da5fa2459b32e76) [PatchTST](https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9) [XLinear 作者源码](https://github.com/Zaiwen/XLinear)

如已取得同一实验的获准归档，可在本地按清单放置原始收据和必要图表产物。运行器核验配置和结果后才复用。历史分数汇总可放在 `xian/outputs/XLinear-全文复现实测.csv`，论文轨迹数字化参考可放在 `xian/work/dl-full-data/figure-windows/published_curve_traces.csv`。这些文件与本地训练产物都由 Git 忽略。

## 训练、核验和制图

在具备 CUDA 的 Linux 主机上，使用 Python 3.11 和 `新方案/runner/cluster/environment-requirements.txt` 安装依赖。PyTorch cu124 wheel 需要 PyTorch cu124 软件源，例如 `uv pip install --index https://download.pytorch.org/whl/cu124 --default-index https://pypi.org/simple -r 新方案/runner/cluster/environment-requirements.txt`。

```bash
python -B 新方案/runner/campaign.py status
python -B 新方案/runner/campaign.py run --phase pilot
python -B 新方案/runner/campaign.py run --phase all --continue-on-error
python -B 新方案/runner/profile_spee.py run --continue-on-error
python -B 新方案/runner/external/run_comparators.py run --group table5 --output 新方案/results/external/plan --plan
python -B 新方案/runner/verify_delivery.py --refresh --require-complete
```

论文结果由 `audit_datasets.py`、`plot_paper_tables.py`、`plot_paper_examples.py`、`plot_model_wiring.py` 和 `plot_spee.py` 生成。`test_fastpaths.py` 和 `cluster/check_epoch_resume.py` 验证计算路径与恢复。比较组、窗口与测速参数见[外部基线说明](新方案/runner/external/README.md)。

## 多机运行

将 `新方案/runner/cluster/control.example.json` 复制到仓库外，填写节点地址、用户名、远端工作目录及基础 Python 路径。提前通过受信渠道确认 SSH 主机公钥，并写入本机 `known_hosts`。控制端还需安装 Paramiko。

```bash
python -B 新方案/runner/cluster/shards.py freeze
python -B 新方案/runner/cluster/build_bundle.py
python -B 新方案/runner/cluster/control.py setup --config /path/to/cluster.local.json
python -B 新方案/runner/cluster/control.py run --config /path/to/cluster.local.json
```

控制器默认通过隐藏输入获取密码。经受信的秘密管理工具自动调用时，`--password-stdin` 按 `--nodes` 的顺序从标准输入读取密码，每个节点一行。安装和控制命令把生成状态与收据写到本地结果目录。`pause` 保留已持久化的逐轮状态，`start` 继续相同分片。支持逐轮恢复的 XLinear 和 eager 外部训练从最后一个完整检查点继续。外部 CUDA Graph 训练和独立测速按整项重跑。

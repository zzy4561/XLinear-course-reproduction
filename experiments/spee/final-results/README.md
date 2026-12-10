# SPEE 全量实验结果

2026 年 12 月 9 日完成严格验收。三台节点共提交 1,570 项有效结果，其中 1,401 项 XLinear 训练、149 项外部对照和 20 项 XLinear 测速。

| 文件 | 内容 |
| --- | --- |
| [`node-task-metrics.csv`](node-task-metrics.csv) | 三台节点 1,570 项逐任务指标、种子和运行协议 |
| [`controlled-full-series.csv`](controlled-full-series.csv) | 195 个受控配置的三种子原版与 SPEE 配对汇总 |
| [`paper-tables-2-9.csv`](paper-tables-2-9.csv) | 论文表 2 至表 9 的原文结果、复跑及改进版对照 |
| [`final-status.json`](final-status.json) | 严格验收和覆盖统计 |
| [`SPEE-MS-comparison.xlsx`](SPEE-MS-comparison.xlsx) | 94 个单目标配置的逐项分析和筛选汇总 |

步长、数据切分和逐项配置可在冻结实验清单中核对。作者协议成绩与固定预算三种子结果使用各自的比较口径。[实验说明](../README.md) · [论文](https://doi.org/10.1609/aaai.v40i24.39121)

训练权重和预测值在 [GitHub Releases](https://github.com/zzy4561/XLinear-course-reproduction/releases)。预测文件保留预测值和测试窗索引，原始观测与训练数据保存在本机归档。

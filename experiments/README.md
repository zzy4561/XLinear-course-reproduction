# XLinear 实验记录

这里收录课程复现、门控压缩、Traffic 等价推理重写、预测误差改进及跨数据集验证。每项结果按实际数据划分、预测步数、种子和精度设置阅读。

| 实验 | 数据与范围 | 结果和复现材料 |
| --- | --- | --- |
| 作者配置复现与敏感性 | ETTh1、ETTh2，96→96，MS，三种子。另有 ETTh1 五组训练敏感性对照 | [复现报告](artifacts/ett-reproduction-review/reproduction.pdf) · [逐轮曲线](artifacts/ett-reproduction-review/official-learning-curves.pdf) · [日志和复现包](artifacts/ett-reproduction-audit-evidence.zip) · [敏感性结果](artifacts/ett-rq5/ett-rq5-sensitivity.json) |
| 原版、共享权重、窄门控 | ETTh1、ETTh2 和 Weather。Weather 覆盖 96 和 336 步。三种子，记录整体及分段误差 | [ETT 结果](artifacts/xlinear-three-seed-results.json) · [Weather 结果](artifacts/xlinear-weather-gate-results.json) · [运行日志](run-records/) |
| 高维变量门控筛选和路由 | Traffic，862 个变量。参数化门控、筛选、动态路由和相应计算开销 | [门控对照](artifacts/traffic-variable-gate-results.json) · [门控复现包](artifacts/traffic-variable-gate-reproduction.zip) · [路由对照](artifacts/traffic-adaptive-routing-results.json) · [路由复现包](artifacts/traffic-adaptive-routing-reproduction.zip) |
| 等价推理重写 | Traffic 96 步三种子，336 步种子 2028。比较原始、折叠、拆分和分块。同一 checkpoint 配对核对误差、延迟和临时显存 | [Traffic 96 主实验](artifacts/traffic-main-innovation-results.json) · [主实验复现包](artifacts/traffic-main-innovation-evidence.zip) · [Traffic 336](artifacts/traffic-336-seed-2028-results.json) · [点对点精度核查](artifacts/xlinear-folding-precision-check.json) · [早期折叠跑分与小模型 checkpoint](artifacts/xlinear-equivalent-inference.zip) |
| 预测残差和尖峰诊断 | Traffic 的日历残差、尖峰加权和签名探测，保留结果、阶段设计和未通过筛选的方法 | [日历校正](artifacts/traffic-calendar-residual-evidence.zip) · [峰值方案](artifacts/traffic-peak-method-evidence.zip) · [签名实验](artifacts/traffic-signature-onset-evidence.zip) · [运行记录](run-records/) |
| 周历史校正 | Traffic 96 步三种子和 336 步单种子，含窄模型、简单混合、延迟与逐天误差对照 | [96 步结果](artifacts/traffic-weekly-analogs-results.json) · [96 步复现包](artifacts/traffic-weekly-analogs-evidence.zip) · [336 步结果](artifacts/traffic-336-weekly-analog-results.json) · [336 步复现包](artifacts/traffic-336-weekly-analog-evidence.zip) |
| 周历史校正跨数据集验证 | ETTh1、ETTh2 的 MS 实验未改善。Electricity 的 321 路多变量任务用三种子和 96、192 小时历史做对照 | [ETT 结果](artifacts/ett-weekly-transfer-results.json) · [ETT 复现包](artifacts/ett-weekly-transfer-evidence.zip) · [Electricity 结果](artifacts/electricity-weekly-analogs-results.json) · [Electricity 复现包](artifacts/electricity-weekly-analogs-evidence.zip) |
| 共同波动预测头 | Traffic 96／336 步和 Electricity 96 步，各三种子，底座输入为过去 96 小时。含独立前向校验和迁移诊断 | [方法与复跑命令](common-mode-readout.md) · [逐种子与逐天结果](artifacts/common-mode/) |

## 主要测量结果

- Traffic 96 的严格 FP32 测量中，单样本拆分推理由 2.32 ms 降至 1.27 ms。批量 16 的分块版本由 46.97 ms 降至 19.11 ms，峰值临时显存由 1,301.16 MiB 降至 66.63 MiB。三个种子配对测试中，拆分和分块的总体 MSE 变化绝对值均小于 `5e-9`。[同权重对照](artifacts/traffic-main-innovation-results.json)
- Traffic 96 的完整周历史校正将平均测试 MSE 从 0.45735 降到 0.41634，MAE 从 0.30533 降到 0.27180。[逐种子和同历史对照](artifacts/traffic-weekly-analogs-results.json)
- Electricity 96 的完整校正将平均测试 MSE 从 0.14670 降到 0.13338，MAE 从 0.24336 降到 0.23184。在三个种子上均优于直接和上周实测做加权平均。192 小时模型加同样校正得到 0.13196 MSE 和 0.23151 MAE。[跨数据集对照](artifacts/electricity-weekly-analogs-results.json)

## 阅读与运行

- [课程 README](../README-course.md) 提供 ETT 复现和 Traffic 96 等价推理的仓库内运行入口。[推理转换实现](../project/fold_xlinear_inference.py) 可直接加载已训练的多变量 XLinear 权重。
- [实验产物](artifacts/) 保存结果 JSON、图表、历史复现包和报告。[运行记录](run-records/) 保存训练与评估日志、协议、设计记录和阶段结果。归档里的本机绝对路径换成了相对路径。
- [历史脚本](scripts/) 按实验时的独立工作目录布局保存。复跑时建立单独目录，将课程仓库检出为其中的 `XLinear-course-reproduction/`，按对应复现包的说明把所需脚本放到仓库旁。旧脚本需要前序权重时，先按各运行协议重新训练。数据按复现说明下载，登记的校验值可用于核对版本。
- Traffic 和 Electricity 的上述实验采用每模型三轮的固定预算。Traffic 336 的等价推理和周历史校正早期报告使用种子 2028，共同波动预测头的 336 步实验使用三个种子。各项精度与速度结果应结合对应数据划分、dtype 和同设备测量配置解读。

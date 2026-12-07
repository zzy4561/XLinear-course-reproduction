# Traffic 96 步周周期残差 XLinear

## 方法

用训练集为每个传感器计算 168 个「星期几 × 小时」中位数。输入减去对应的周期模板，用宽度 1024 的 XLinear 预测残差，输出加回未来已知时刻的模板。时间门控宽度 400、变量门控宽度 64。推理沿用原项目的等价变换，单条用拆分版，批量 16 用 tile256 分块版。

## 复跑

把三个 Python 脚本放在工作区的 work 目录。该目录下应有 XLinear-course-reproduction 仓库，包含 project/traffic_inference.py 和 project/fold_xlinear_inference.py，Traffic 数据放在 work/traffic-tslib.download。脚本会校验数据 SHA-256。已训练的满宽基线权重来自 project/traffic_inference.py 的原实验，位于 work/traffic-main-innovation/seed-2025.pt 等。

依赖使用 CUDA 版 PyTorch、pandas、NumPy 和 scikit-learn。实验使用 RTX 4060 Laptop、PyTorch 2.11.0+cu128，BF16 混合精度训练、FP32 推理并关闭 TF32。

```powershell
python work/traffic_calendar_diagnostic.py
python work/run_traffic_calendar_train.py --seeds 2025 --variants calendar narrow
python work/run_traffic_calendar_train.py --seeds 2026 2027 --variants calendar
python work/run_traffic_calendar_eval.py --split val --seeds 2025
python work/run_traffic_calendar_eval.py --split test --seeds 2025 2026 2027
```

日志记录每轮的训练与验证指标和最佳权重指纹。准确度与延迟的主对照是三种子的宽度 2048 满宽版。同宽度但无周期的消融使用种子 2025。测试延迟和显存以模型前向为范围，批量使用验证集固定真实窗口；新方法的周期表查找和残差恢复也包含在前向中。数据、模型权重和第三方依赖需要按上面说明准备。课程最终提交仍沿用原仓库。

## 失败诊断

最终测试集上，三种子的 MAE 比满宽版低，MSE 比满宽版高。用训练集每个传感器的第 95 百分位分组，在种子 2025 上测到高占用预测点贡献了 MSE 的净恶化。代码只用训练集定分组阈值，真实目标只用于事后分组。随后用验证集拟合了轻量校准，它没有修复最终测试上的 MSE 差距。

```powershell
python work/traffic_calendar_error_breakdown.py
python work/traffic_calendar_peak_calibration.py
```

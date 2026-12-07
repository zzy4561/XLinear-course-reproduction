# Traffic 336-hour historical analog run

Seed 2028, original-width prior checkpoint and one newly retrained width-1024 checkpoint. Keep the old 336-hour recipe, t_ff 336, c_ff 48, 16 per batch, BF16 autocast and three epochs. Inference and calibration use FP32 with TF32 disabled. Start the benchmark with a compatible PyTorch environment and the baseline from the original course repo in the work directory.

```powershell
python work/traffic_336_weekly_analog.py
```

The run requires the original Traffic data at work/traffic-tslib.download, the repository at work/XLinear-course-reproduction and the earlier full-width checkpoint under work/traffic-336-seed-2028/seed-2028.pt. Results are staged after full and narrow decisions. Training only creates a new narrow checkpoint. Historical analogs index actual timestamps and compare each index against forecast issue time. Raw high-occupancy values are defined by the per-sensor 95th percentile in the training split.

Latency includes in-memory history preparation, XLinear forward and correction. CUDA Graph also includes static-input copies and cloning the replay output. The standard Traffic test period was used in earlier model comparisons, so these tests are retrospective.

Run `python work/check_336_analog_reuse.py` to verify that reusing the same week-length correction inputs for both outputs preserves the output and to benchmark the smaller transient memory footprint. Accuracy metrics refer to the original equivalent correction. The buffer reuse check compares both computation paths in FP32 on 64 distinct validation origins.

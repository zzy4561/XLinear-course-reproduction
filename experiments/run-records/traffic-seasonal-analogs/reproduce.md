# XLinear with calendar-aligned historical analogs on Traffic

This experiment keeps XLinear's 96-hour input and output unchanged. The correction has access to the matching measured hours one week earlier, plus a past-only agreement statistic built from 24-hour blocks. Consequently the full system can use up to 192 hours of sensor history. The comparison includes a calendar-only correction and a same-size daily analog correction. Phase templates, P95 cutoffs and scaling are computed from the training period.

Coefficients are fit separately per forecast day on the first 1107 validation origins. The final 459 validation origins follow a 95-origin embargo. This experiment reuses the project's previously examined Traffic test partition and does not establish external validation.

## Re-run layout

Put the Python scripts in the workspace work directory alongside the XLinear-course-reproduction checkout and its existing project benchmark files. Keep the Traffic download under work/traffic-tslib.download. The existing full checkpoints and the seed-2025 narrow baseline come from the prior experiments. Install CUDA PyTorch, NumPy, pandas and scikit-learn. Execute under the Python environment used for the original benchmarks.

```powershell
python work/traffic_seasonal_analogs.py
python work/traffic_analogs_narrow.py
python work/benchmark_analogs_graph.py
```

FP32 with TF32 disabled was used for evaluation. Narrow training follows the prior BF16 AMP settings. Inference timing covers model forward, in-memory history retrieval and correction. CUDA Graph records, when present, additionally include copying inputs and issue indices into static buffers and cloning the replay output, for fixed measured batch shapes.

Additional controls can be run with `python work/check_weekly_analog_controls.py` (same prior-week observations on the full model) and `python work/check_narrow_analog_controls.py` (same weekly observations on all three narrow models). These are post-hoc ablations evaluated with coefficients fit only on the early calibration block.

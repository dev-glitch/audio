# Performance Baseline Log

Use this file to record baseline and post-change metrics for:
- Orange Pi + UMA-16 (`16ch`, `3 beams`, `--hop-sec 0.48`)
- M4 MacBook Air (mono and multichannel where available)

Recommended benchmark harness:
- `tools/benchmark_modes.sh`
- `tools/simulated_speed_pass.sh` (offline, no mic hardware required)
- `src/bin/speed_pass_compare.rs` (compare/report helper for `speed_pass --summary-json` artifacts)
- Directory compare mode matches same-named JSON summaries. `tools/benchmark_modes.sh` clears old `*.json` speed-pass artifacts before generating a new set.

Offline synthetic speed pass (single scenario):
- `cargo run --release --bin speed_pass -- --model ../yamnet_with_embeddings.onnx --hop-sec 0.48 --seconds 30 --batch-size 3 --summary-json /tmp/speed_pass_summary.json`
- Use `--simulate-fft-delay-ms` and `--simulate-inference-delay-ms` to emulate weaker hardware.
- The JSON summary captures the run metadata, timing percentiles, and miss counters without parsing terminal output.
- `tools/benchmark_modes.sh` can turn those JSON summaries into a gate when `PERF_BASELINE_DIR` is set.
- `tools/benchmark_modes.sh --speed-pass-only --perf-baseline-mode required --perf-baseline-dir <dir>` or `--perf-baseline-pack <tar.gz>` is the noninteractive no-mic gate form; missing baselines fail before a summary-only compare can pass by accident.
- `tools/benchmark_modes.sh` skips RKNN by default; pass `--include-rknn` or `RUN_RKNN=1` only when intentionally running a backend comparison.
- `speed_pass_compare` emits both a JSON report and a human-readable summary.

## 2026-04-13 Host Baseline (MacBook Air M4)

Commands run from the repo root:
- `cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin speed_pass -- --model yamnet_with_embeddings.onnx --hop-sec 0.48 --seconds 5 --warmup-frames 2 --batch-size 3 --summary-json /tmp/yamnet_speed_pass_summary.json`
- `cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin onnx_inference_bench -- --model yamnet_with_embeddings.onnx --iterations 12 --warmup-iterations 2 --batch-size 3 --summary-json /tmp/yamnet_onnx_inference_bench.json`
- `cargo run --manifest-path yamnet-rust/Cargo.toml --release --bin spatial_path_bench -- --mode spatial-batch --model yamnet_with_embeddings.onnx --iterations 12 --warmup 2 --summary-json /tmp/yamnet_spatial_path_bench.json`

Observed results:
- `speed_pass`: stage mean `6.40 ms`, p95 `29.25 ms`, deadline misses `0/11`, utilization `~1.3%` of the `480 ms` hop budget
- `onnx_inference_bench`: batched ONNX `2201 us/frame` vs single-call `2963 us/frame` (`~1.35x` speedup, `454 fps` vs `338 fps`)
- `spatial_path_bench`: total mean `8.51 ms`, beam mean `4.03 ms`, inference mean `4.01 ms`, transpose mean `0.36 ms`

Current recommendation:
- Keep ONNX as the primary backend.
- Prefer batched ONNX for the multi-beam path; host data shows a clear win with no sign of deadline pressure.
- Treat the current `0.48 s` hop budget as comfortable on host hardware; the delay-and-sum inner loop has a host-safe fast path now, but target impact still needs Orange Pi measurement.
- Use the launcher env knobs for target trials instead of editing the service: `YAMNET_PIPELINE=on`, `YAMNET_ORT_THREADS=1|2|4`, `YAMNET_BEAM_BATCH=on|off`, `YAMNET_DOA_BAND_VOTING=off`, and `YAMNET_DOA_BAND_COUNT=1`.
- When invoking `spatial_path_bench` from the repo root with `--manifest-path`, pass `--model yamnet_with_embeddings.onnx` explicitly so the model path resolves correctly.

## 2026-05-31 Pinned Local Gate Baseline (MacBook Air M4)

Checked-in baseline directory:
- `yamnet-rust/perf_baselines/macbook-air-m4-20260531/speed_pass/`

Gate command from `yamnet-rust/`:
```bash
LOG_DIR=/tmp/yamnet_perf_gate_check \
SPEED_PASS_SECONDS=5 \
SPEED_PASS_WARMUP_FRAMES=2 \
SPEED_PASS_BATCH_SIZE=3 \
HOP_SEC=0.48 \
tools/benchmark_modes.sh \
  --speed-pass-only \
  --perf-baseline-mode required \
  --perf-baseline-dir perf_baselines/macbook-air-m4-20260531/speed_pass
```

Validation on 2026-05-31:
- Required baseline mode enabled against the checked-in baseline directory.
- Live modes were skipped with `RUN_LIVE_MODES=0` via `--speed-pass-only`.
- `speed_pass_compare --fail-on-regression` reported `speed_pass regression gate OK`.
- Missing baseline directory check failed fast before running speed-pass work.

## Baseline Capture Template

Date:
Commit:
Hardware:
Model backend:
Command:
Mode:
- onnx_baseline_spatial
- onnx_batched_spatial
- onnx_mono_pipeline
- onnx_spatial_pipeline
- rknn_spatial (optional; only with `--include-rknn` / `RUN_RKNN=1`)

### Runtime counters (5s snapshots)
- dropped_mono:
- dropped_interleaved:
- onnx_failures:
- rknn_failures:
- fallbacks:
- pipeline_submit_drops:
- pipeline_invalid_results:
- pipeline_stale_results:
- last_success_age:

### Stage timings (`--profile`)
- FFT ms (mean/p95):
- Inference ms (mean/p95):
- Stage ms (mean/p95):
- Loop ms (mean/p95):
- Frame period ms (mean/p95):
- Known-angle DoA p90 error:

### Notes
- queue spikes:
- backend instability:
- observed false positives/negatives:
- summary_json_artifact:

## Comparison Rules

- A retrained/custom head artifact should only replace baseline if validation F1 is not lower than baseline for that head.
- RKNN quantized artifacts should only be adopted if activation behavior remains stable and no sustained queue drops are introduced.
- Batched ONNX should only replace per-beam ONNX if `onnx_failures` does not increase and p95 inference time improves in the same topology.
- Pipeline mode should only replace synchronous mono mode if end-to-end loop p95 does not regress and pipeline drop counters remain at zero.
- Spatial pipeline mode should only replace synchronous spatial ONNX if DoA responsiveness remains acceptable and `pipeline_submit_drops` / `pipeline_stale_results` stay near zero on the target topology.
- DoA band-voting reductions should only replace defaults if p95/p90 timing improves and known-angle p90 error remains within the active target, currently `<=5 deg` per source after warmup.

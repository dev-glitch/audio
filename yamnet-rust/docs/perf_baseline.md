# Performance Baseline Log

Use this file to record baseline and post-change metrics for:
- Orange Pi + UMA-16 (`16ch`, `3 beams`, `--hop-sec 0.48`)
- M4 MacBook Air (mono and multichannel where available)

Recommended benchmark harness:
- `tools/benchmark_modes.sh`
- `tools/simulated_speed_pass.sh` (offline, no mic hardware required)

Offline synthetic speed pass (single scenario):
- `cargo run --release --bin speed_pass -- --model ../yamnet_with_embeddings.onnx --hop-sec 0.48 --seconds 30 --batch-size 3`
- Use `--simulate-fft-delay-ms` and `--simulate-inference-delay-ms` to emulate weaker hardware.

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
- rknn_spatial

### Runtime counters (5s snapshots)
- dropped_mono:
- dropped_interleaved:
- onnx_failures:
- rknn_failures:
- fallbacks:
- pipeline_submit_drops:
- pipeline_invalid_results:
- last_success_age:

### Stage timings (`--profile`)
- FFT ms (mean/p95):
- Inference ms (mean/p95):
- Stage ms (mean/p95):
- Loop ms (mean/p95):
- Frame period ms (mean/p95):

### Notes
- queue spikes:
- backend instability:
- observed false positives/negatives:

## Comparison Rules

- A retrained/custom head artifact should only replace baseline if validation F1 is not lower than baseline for that head.
- RKNN quantized artifacts should only be adopted if activation behavior remains stable and no sustained queue drops are introduced.
- Batched ONNX should only replace per-beam ONNX if `onnx_failures` does not increase and p95 inference time improves in the same topology.
- Pipeline mode should only replace synchronous mono mode if end-to-end loop p95 does not regress and pipeline drop counters remain at zero.

# MacBook Air M4 Speed-Pass Baseline

Pinned local baseline for offline `speed_pass` regression checks on the user's
MacBook Air M4 class host. This is not an Orange Pi target baseline and should
not be used to judge on-device deployment performance.

Generated from `yamnet-rust/` on 2026-05-31:

```bash
LOG_DIR=/tmp/yamnet_speed_pass_baseline_macbook_air_m4_20260531 \
SUMMARY_DIR=perf_baselines/macbook-air-m4-20260531/speed_pass \
SPEED_PASS_SECONDS=5 \
WARMUP_FRAMES=2 \
BATCH_SIZE=3 \
HOP_SEC=0.48 \
tools/simulated_speed_pass.sh
```

Run the noninteractive local regression gate from `yamnet-rust/`:

```bash
LOG_DIR=/tmp/yamnet_perf_gate_check \
SPEED_PASS_SECONDS=5 \
WARMUP_FRAMES=2 \
BATCH_SIZE=3 \
HOP_SEC=0.48 \
tools/benchmark_modes.sh \
  --speed-pass-only \
  --perf-baseline-mode required \
  --perf-baseline-dir perf_baselines/macbook-air-m4-20260531/speed_pass
```

The JSON summaries keep `model` as `../yamnet_with_embeddings.onnx` so the
baseline matches the `benchmark_modes.sh` default when run from `yamnet-rust/`.

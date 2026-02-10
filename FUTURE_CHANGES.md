# Future Changes / Backlog

This file tracks follow-up improvements that were intentionally kept out of the restored February 8 snapshot (`0331f97`).

## Audio I/O robustness

- Add strict startup validation:
  - fail fast if requested `--spatial-channels` is not available on selected device
  - fail fast if capture is near-silent for an initial check window
- Improve device selection:
  - prefer interfaces with higher input channel count when multi-channel mode is requested
  - show richer `--list-input-devices` info (default channels, max channels)
- Add optional input gain (`--input-gain`) for weak microphone paths.

## Performance and latency

- Keep spatial delay math precomputed per beam (avoid trig/delay recompute in inner loop).
- Keep TDOA estimation optimized with bounded correlation length + stride.
- Consider sparse mel filterbank projection to reduce multiply count in feature extraction.
- Add buffer pooling in audio callback path to reduce allocation churn.

## Runtime diagnostics

- Add actionable warnings for:
  - persistent low RMS input
  - queue drop spikes
  - channel mismatch between request and actual capture
- Add startup summary line showing resolved capture topology and any fallbacks.

## Hardware integration

- Finalize MAX7219 runtime path on target hardware (SPI writer bridge + health checks).
- Validate UMA-16 capture behavior on Orange Pi 5 Pro with real-device test matrix.
- Revisit RKNN runtime integration and compare ONNX vs RKNN latency/throughput on-device.

## Validation + profiling

- Add reproducible profiling docs for Orange Pi:
  - `--profile` stage timings
  - `perf stat` / `perf record` workflow
- Add lightweight regression checks for:
  - DoA path correctness on synthetic multi-channel signals
  - capture fallback behavior
  - custom-head output stability

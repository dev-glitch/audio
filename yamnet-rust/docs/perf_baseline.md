# Performance Baseline Log

Use this file to record baseline and post-change metrics for:
- Orange Pi + UMA-16 (`16ch`, `3 beams`, `--hop-sec 0.48`)
- M4 MacBook Air (mono and multichannel where available)

## Baseline Capture Template

Date:
Commit:
Hardware:
Model backend:
Command:

### Runtime counters (5s snapshots)
- dropped_mono:
- dropped_interleaved:
- onnx_failures:
- rknn_failures:
- fallbacks:
- last_success_age:

### Stage timings (`--profile`)
- FFT ms (mean/p95):
- Inference ms (mean/p95):

### Notes
- queue spikes:
- backend instability:
- observed false positives/negatives:

## Comparison Rules

- A retrained/custom head artifact should only replace baseline if validation F1 is not lower than baseline for that head.
- RKNN quantized artifacts should only be adopted if activation behavior remains stable and no sustained queue drops are introduced.

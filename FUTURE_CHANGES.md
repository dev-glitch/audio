# Future Changes / Backlog

This file tracks follow-up improvements that were intentionally kept out of the restored February 8 snapshot (`0331f97`).

## Status

Implemented in current tree:
- strict startup validation + optional lenient fallback (`--lenient-startup`)
- startup near-silence guard (`--startup-silence-sec`, `--startup-silence-rms`)
- richer device enumeration and channel-aware auto device pick for multichannel requests
- optional input gain (`--input-gain`)
- callback buffer pooling for mono/interleaved capture queues
- sparse mel projection in feature extraction
- precomputed per-beam delay tables per processing interval
- actionable diagnostics for persistent low RMS and queue drop spikes
- startup summary line with resolved topology and fallback notes
- MAX7219 bridge + health-file runtime path (`--max7219-bridge-file`, `--max7219-health-file`)
- reproducible profiling workflows (`tools/profile_orangepi.sh`, README `perf` commands)
- backend compare workflow scaffold (`tools/compare_backends.sh`)
- added regression tests for DoA solver, capture fallback behavior, custom-head score stability

Remaining items that require on-device execution (not completed in this repo by code changes alone):
- UMA-16 capture validation matrix execution on Orange Pi 5 Pro
- ONNX vs RKNN latency/throughput benchmark run + result capture on target hardware

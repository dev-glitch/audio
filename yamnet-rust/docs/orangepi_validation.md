# Orange Pi Validation Matrix

This checklist is for on-device validation of capture, spatial processing, and backend performance.

Latest successful non-hardware validation artifact before the next board session:
- `/tmp/yamnet_orangepi_offline_validate_20260422_164518`

## 0) Offline Speed-Pass (No Hardware Dependency)

Run:
```bash
cd yamnet-rust
tools/simulated_speed_pass.sh
```

Verify:
- baseline scenario has zero or near-zero deadline misses on your dev machine
- simulated scenarios show increasing stage time and miss rate as delays increase
- use these outputs to estimate safe `--hop-sec` before running on target hardware

## 1) Capture + Topology

Run:
```bash
cd yamnet-rust
cargo run --release -- --list-input-devices
```

Verify:
- selected interface reports expected channel count
- startup summary line shows requested/resolved spatial channels correctly
- strict startup mode fails when requesting unavailable spatial channels
- lenient startup mode (`--lenient-startup`) falls back with warnings

## 2) Startup Silence Guard

Run with strict defaults and expected live input:
```bash
cd yamnet-rust
cargo run --release -- --model ../yamnet.onnx --class-map ../yamnet_class_map.csv
```

Verify:
- startup RMS line is printed
- near-silent input fails fast unless `--lenient-startup` is set

## 3) UMA-16 Spatial Path

Run:
```bash
cd yamnet-rust
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --input-device uma \
  --mic-preset uma16 \
  --spatial-channels 16 \
  --num-beams 3 \
  --hop-sec 0.48
```

Verify:
- DoA values are stable for fixed source direction
- direction changes follow source movement
- queue drop spikes do not persist under target load

## 4) MAX7219 Bridge + Health

Run with bridge + health files:
```bash
cd yamnet-rust
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --max7219-frame-file /tmp/max7219_frame.txt \
  --max7219-bridge-file /tmp/max7219_bridge.in \
  --max7219-bridge-physical-order TL,TR,BL,BR \
  --max7219-health-file /tmp/max7219_health.txt
```

Verify:
- frame file updates on direction bucket changes
- bridge endpoint receives payload writes
- health file status stays `healthy` (or explains degradation via `last_error`)

Built-in remap is applied only on Orange Pi runtime profile.
Optional external bridge-side remap process:
(`--physical-order` is daisy-chain order from controller `DIN` side through the `DOUT -> DIN` jumper)
```bash
cd yamnet-rust
cargo run --release --bin max7219_bridge_permute -- \
  --bridge-in /tmp/max7219_bridge.in \
  --bridge-out /tmp/max7219_bridge.out \
  --physical-order TL,BL,TR,BR \
  --health-file /tmp/max7219_health.txt
```
The legacy `python3 tools/max7219_bridge_permute.py ...` entrypoint still forwards to the same Rust implementation.

Verify:
- transition log prints bucket changes with `status=healthy`
- `module_order` in `/tmp/max7219_bridge.out` matches configured physical order

## 5) ONNX vs RKNN Compare

Use script:
```bash
cd yamnet-rust
tools/compare_backends.sh
```

Verify:
- RKNN run is functional on target runtime
- `FFT`/`Inference` timing lines are produced for both backends
- throughput and drop behavior are acceptable for deployment mode

## 6) Mode Matrix (Baseline vs Batched vs Pipeline)

Use script:
```bash
cd yamnet-rust
tools/benchmark_modes.sh
```

Verify:
- `onnx_batched_spatial` shows lower or equal p95 inference vs `onnx_baseline_spatial`
- no sustained increase in `onnx_failures` after batching is enabled
- `onnx_mono_pipeline` keeps `pipeline_submit_drops=0` and `pipeline_invalid_results=0`
- logs are captured per mode in the script output directory

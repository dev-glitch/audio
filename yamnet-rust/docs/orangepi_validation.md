# Orange Pi Validation Matrix

This checklist is for on-device validation of capture, spatial processing, and backend performance.

Latest successful non-hardware validation artifact before the next board session:
- `/tmp/yamnet_orangepi_offline_validate_20260422_164518`

Next on-device artifact target:
- `artifacts/orangepi_validation_matrix/<YYYYMMDD_HHMMSS>/`
- Include `operator_summary.md`, raw captures, replay scores, runtime logs, `/tmp/yamnet-orangepi-multi-source.jsonl`, live-view transcript, and batching/beam-scan A/B summaries. ONNX-vs-RKNN backend comparison is out of the current requested pass.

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

## 5) ONNX vs RKNN Compare (Optional, Not Current Pass)

Use script:
```bash
cd yamnet-rust
tools/compare_backends.sh
```

Verify:
- RKNN run is functional on target runtime
- `FFT`/`Inference` timing lines are produced for both backends
- throughput and drop behavior are acceptable for deployment mode
- Record the deployment-default recommendation in `operator_summary.md`; do not change backend defaults from host-only data.
- Skip this section unless backend comparison is explicitly reopened.

## 6) On-Target Batching + Candidate Default A/B

From the Mac once SSH is available:
```bash
tools/orangepi/run_on_target_batching_ab.sh --trial-sec 45
```

For local preview without a connection:
```bash
tools/orangepi/run_on_target_batching_ab.sh --dry-run
```

Verify:
- `artifacts/orangepi_on_target_ab/<run_id>/operator_summary.md` exists after pull
- `current_default`, `batch_off`, `batch_on`, `beam_scan_off`, and `candidate_default` each have recognition CSV, DoA CSV, multi-source JSONL, latency JSONL, stdout/stderr logs, and an exit code
- `batch_on` does not increase `onnx_failures` and improves or matches p90/p95 timing versus `batch_off`
- `current_default` / `candidate_default` retain acceptable known-angle p90 error versus `beam_scan_off`
- quiet-room silence runs still do not reach `custom_head_latched` with default-on beam scan

## 7) Mode Matrix (Host/Local Baseline vs Batched vs Pipeline)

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
- `rknn_spatial` is skipped unless `--include-rknn` or `RUN_RKNN=1` is supplied

## 8) Multi-Source Live View + Beam-Scan A/B

Run the service/default path and save:
```bash
bash tools/orangepi/live_recognition_doa_view.sh --mode text --show-deg --from-beginning
```

Then run matched fixed-angle passes with:
- default service settings
- `YAMNET_DOA_BEAM_SCAN=off`

Verify:
- `/tmp/yamnet-orangepi-multi-source.jsonl` contains repeatable `src1`/`src2` rows during two-source placement
- circular p90 error is `<=5 deg` per known target after warmup
- quiet-room silence runs do not reach `custom_head_latched`
- default-on beam scan preserves or improves accepted-frame density / p90 error versus the opt-out run

## 9) Direct-Link Recovery Guard

On a newly preseeded card, verify:
```bash
ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 \
  'systemctl status direct-link-recover-guard.timer --no-pager; ip -br addr; tail -80 /var/lib/orangepi-recovery/direct-link-recover.log'
```

Verify:
- `direct-link-recover-guard.timer` is enabled and active
- the wired interface has `192.168.77.2/24` after cold boot and reboot
- the recovery log shows `already has` or `reasserted` without repeated link disruption

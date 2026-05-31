# YAMNet Rust + Rescue Heads

Real-time YAMNet inference in Rust with a low-latency audio pipeline, temporal stabilization, and task-specific custom heads trained on YAMNet embeddings.

This repo includes:
- A Rust runtime (`yamnet-rust/`) for live microphone inference.
- Base YAMNet models (`yamnet.onnx`, `yamnet_with_embeddings.onnx`).
- Python tooling to export embeddings-capable ONNX and train heavier custom-head workflows.
- A TensorFlow reference model definition (`yamnet.py`) kept only as a non-runtime reference.

## Documentation Map

- Start here for repo-level usage and supported workflows.
- Use `tools/orangepi/README.md` for the stable Orange Pi bring-up and deploy path.
- Use `tools/orangepi/HANDOFF.md` for the current board state, warnings, and field notes.
- Use `yamnet-rust/docs/python_surface_ownership.md` for the Python-vs-Rust tooling boundary.
- Deferred engineering follow-up lives in `docs/ai/60-debt.yaml`.

## What Is Implemented

### Runtime performance enhancements
- ONNX Runtime configured with graph optimization level 3.
- Explicit thread control (`--ort-threads`, `inter_threads=1`) for predictable CPU behavior.
- Preallocated hot-path buffers in feature extraction and inference to avoid repeated allocations.
- Ring-buffer based audio ingestion with queue overflow accounting.
- Callback buffer pooling for audio capture queues to reduce allocation churn.
- Pooled mono pipeline buffers (waveform/spectrogram/scores/embeddings) to reduce per-frame heap churn in async mode.
- Bundled `--detection-profile fast|balanced|accurate` presets for one-flag speed vs responsiveness tuning.
- Adaptive idle skipping in mono ONNX mode (enabled by the `fast` detection profile) to save CPU between inactive frames without stretching active detections.
- Built-in one-shot capture/replay flow for collecting short real-room sessions and rerunning them offline later.
- Release profile tuned for runtime (`opt-level=3`, fat LTO, single codegen unit, strip symbols, abort-on-panic).
- Fast resampling path:
  - Identity path when device is already at 16 kHz.
  - FIR decimation path for near-integer downsample ratios.
  - Linear interpolation fallback for other rates.
- Sparse mel filterbank projection (skip zero-weight bins) to reduce mel multiply count.
- Precomputed per-beam delay tables per processing interval (avoids repeated delay math in the sample loop).

### Accuracy and robustness enhancements
- DC offset removal per chunk before spectrogram generation.
- Adaptive mel-band noise floor tracking on low-RMS frames.
- Mild spectral subtraction (`--noise-reduction`) before log compression.
- Bundled `--audio-profile clean|default|noisy` presets so preprocessing can be biased toward quiet rooms or noisier backgrounds without retraining.
- Temporal smoothing (`MovingAverage`) over class scores.
- Hysteresis latching (`on/off` thresholds) for stable event state.
- Configurable inference hop (`--hop-sec`, default `0.48`) for overlapped YAMNet-style updates.
- Strict startup validation by default:
  - channel-request mismatch can fail fast
  - near-silent startup capture check can fail fast
  - optional `--lenient-startup` mode keeps old fallback behavior

### Custom-head system
- Runtime supports one or many custom logistic heads (`--custom-head` repeatable or comma-separated).
- Heads run on 1024-dim YAMNet embeddings from `yamnet_with_embeddings.onnx`.
- Per-head smoothing + hysteresis for stable activation.
- Supports artifact-driven calibration and thresholds (v4 artifacts) with global fallback controls.
- Supports both single logistic heads and small logistic ensembles (`binary_logreg_ensemble`).
- Safe fallback: heads are disabled if embeddings are unavailable or dimensions mismatch.

### Training and head tooling
- `yamnet-rust/tools/export_yamnet_with_embeddings.py`: exports ONNX with outputs `[scores, embeddings]`.
- `yamnet-rust/tools/download_fsd50k_subset.py`: downloads a small, license-filtered FSD50K subset for labels not in ESC-50 (used for whisper/sigh/gasp).
- `yamnet-rust/tools/train_custom_heads.py`: multi-head trainer with:
  - ESC-50 loading
  - optional mini speech commands ingestion
  - waveform augmentation (gain/shift/noise)
  - SpecAugment-style time/frequency masking
  - optional fire-background mixing for positive examples
  - hard-negative boosting
  - unreadable/macOS resource-fork file skipping
- optional Platt calibration fitting + balanced-F1 threshold recommendation export
- optional ensemble artifact export (`binary_logreg_ensemble`)
- optional label-pack overrides via `yamnet-rust/configs/accuracy_pack_labels.yaml`
- `yamnet-rust/tools/eval_custom_heads.py`: deterministic validation evaluation + threshold sweep export.
- `yamnet-rust/src/bin/merge_custom_heads.rs`: Rust-owned merge utility for averaging raw logits across multiple binary heads.
- `yamnet-rust/tools/merge_custom_heads.py`: compatibility wrapper that forwards to the Rust merge utility.

## Pipeline (Runtime)

1. Capture microphone audio (`cpal`) using `first|average|auto|channel-index` mode.
2. Optionally also capture interleaved multi-channel audio (for spatial DoA/beamforming) when `--spatial-channels >= 2`.
3. Queue chunks into a ring buffer and drain on processing cadence.
4. Resample to 16 kHz and clamp to 0.96 s model chunk size.
5. Compute 96x64 log-mel features (STFT + mel projection + preprocessing).
6. Run YAMNet ONNX inference:
   - Base 521-class scores
   - Optional 1024-d embeddings
7. If spatial is enabled:
   - Estimate a coarse DoA (TDOA-based, grid search).
   - Run simple delay-and-sum beamforming for `--num-beams` steered beams.
8. Fuse beam outputs (`--beam-fusion max|max2mean|mean`).
9. Apply moving average + hysteresis.
10. Evaluate custom heads (if enabled), also with smoothing/hysteresis.
11. Display target events + top-k classes (and DoA degrees when spatial is enabled).
12. Optional: write a MAX7219 2x2 (16x16) arrow frame file on direction bucket changes (`--max7219-frame-file`).

## Spatial/DoA Notes

Spatial support is intentionally simple and fast:
- DoA estimation supports `xcorr` and `gcc-phat` pairwise lag backends; the default runtime path uses band-limited GCC-PHAT for better small-room robustness.
- GCC-PHAT DoA can also vote across multiple sub-bands, which helps when one frequency region is more reflection-heavy than the others.
- DoA is selected by a coarse/fine grid search with pair-consensus refinement, plus alternate-candidate tracking when the angle landscape is ambiguous.
- The multi-beam path now refines geometric DoA with beam-level recognition evidence, biased toward speech-like beams first and meaningful non-speech fallback second.
- DoA output is confidence-gated; low-RMS or ambiguous frames keep the last accepted angle and eventually mark it `stale` instead of dropping to a random replacement.
- Large one-frame DoA jumps now need either stronger confidence, a fresh onset, or a repeat confirmation frame before replacing the previous direction.
- `--doa-room-profile small|default|open` applies bundled reflection-tuning presets; the default is `small` for the current UMA-16 room, and `default`/`open` are opt-out choices for other rooms.
- `--doa-beam-scan on|off` ranks delay-and-sum scan peaks with pair-coherence support and is default-on; use `--doa-beam-scan off` when isolating the non-scan TDOA path.
- Optional `--spatial-calibration path/to/calibration.json` now applies fixed per-channel gain and delay correction to the live planar channels before DoA/beamforming.
- Beamforming is classic delay-and-sum (fractional delays via linear interpolation).
- Microphone geometry selection:
  - `--mic-preset auto` (default): uses UMA-16 geometry when the selected input device name looks like UMA-16/miniDSP, otherwise uses a generic default geometry
  - `--mic-preset uma16` / `--mic-preset uma16-mirrored`: uses the miniDSP UMA-16 MEMS array geometry from Acoular's reference XML
  - `--mic-preset square4`: forces a 4-channel square geometry (~5cm spacing)
  - `--mic-preset default`: generic fallback (square for 4ch, circle placeholder for Nch)
- `--doa-sector front` restricts the search to `[-90, 90]` and is useful for fixed-source calibration runs.
- `--doa-gcc-min-hz` / `--doa-gcc-max-hz` let you narrow GCC-PHAT toward the direct-path-heavy band if your room is especially echoey.

This is not a full source separation system. In crowded/noisy environments, it will:
- give you a useful dominant direction estimate (primary DoA),
- optionally surface a small ranked set of simultaneous candidate directions,
- optionally improve SNR by steering beams,
- but it will not fully disentangle or track multiple simultaneous sources across time.

## Quick Start

### Prereqs
- Rust stable (`rustup`)
- A working input audio device
- Runtime assets are committed in this repo:
  - `yamnet.onnx`
  - `yamnet_with_embeddings.onnx`
  - `yamnet.tflite`
  - `yamnet-rust/models/*.json` custom heads

### Build
```bash
cd yamnet-rust
cargo build --release
```

### Run base YAMNet (single command)
```bash
cd yamnet-rust && cargo run --release -- --model ../yamnet.onnx --class-map ../yamnet_class_map.csv --hop-sec 0.48
```

### Run with rescue custom head
```bash
cd yamnet-rust && cargo run --release -- --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/rescue_combined_head.json --hop-sec 0.48
```

### Run multiple heads at once
```bash
cd yamnet-rust && cargo run --release -- --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/human_vocalization_strict_head.json --custom-head models/knock_tap_door_head.json --custom-head models/distress_proxy_head.json --custom-head models/rescue_combined_head.json --hop-sec 0.48
```

### Run with UMA-16 multi-channel spatial + beams (DoA + MAX7219 scaffold)
```bash
cd yamnet-rust && cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --custom-head models/rescue_combined_head.json \
  --input-device uma \
  --mic-preset uma16 \
  --spatial-channels 16 \
  --num-beams 3 \
  --hop-sec 0.48 \
  --max7219-frame-file /tmp/max7219_frame.txt \
  --max7219-bridge-file /tmp/max7219_bridge.in \
  --max7219-bridge-physical-order TL,TR,BL,BR \
  --max7219-health-file /tmp/max7219_health.txt
```

Built-in bridge module remap is only enabled when runtime profile resolves to Orange Pi.
Set `--max7219-bridge-physical-order` in daisy order from controller `DIN` side to downstream `DOUT -> DIN` side.

External bridge-side remap utility is still available if you want a separate process:
```bash
cd yamnet-rust && cargo run --release --bin max7219_bridge_permute -- \
  --bridge-in /tmp/max7219_bridge.in \
  --bridge-out /tmp/max7219_bridge.out \
  --physical-order TL,BL,TR,BR \
  --health-file /tmp/max7219_health.txt
```
The legacy `python3 tools/max7219_bridge_permute.py ...` command is still supported through a thin compatibility wrapper.

### Run from anywhere (no `cd` required)
```bash
/absolute/path/to/yamnet/yamnet-rust/tools/run_anywhere.sh --hop-sec 0.48
```

### Capture a short room session for later replay
```bash
cd yamnet-rust && cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --input-device "uma" \
  --spatial-channels 16 \
  --capture-prefix /tmp/room_debug \
  --capture-sec 12 \
  --capture-label voice_front_30deg \
  --capture-known-angle-deg 30 \
  --capture-notes "stomach-height handheld, speaker at 30 deg"
```

### Replay a captured session offline
```bash
cd yamnet-rust && cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --spatial-channels 16 \
  --replay-capture /tmp/room_debug_manifest.json \
  --doa-log-file /tmp/replay_doa.csv \
  --recognition-log-file /tmp/replay_recognition.csv \
  --multi-source-log-file /tmp/replay_multi_source.jsonl
```

### Score a replay against a known azimuth
```bash
cd yamnet-rust && cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --spatial-channels 16 \
  --replay-capture /tmp/room_debug_manifest.json \
  --replay-known-angle-deg 30 \
  --replay-score-file /tmp/replay_score.json
```

### Sweep a compact DoA tuning matrix over one replay
Replace `<MAP_CSV>` with the `spatial_channel_map_csv` emitted by `channel_corr_helper`.
```bash
bash yamnet-rust/tools/replay_score_sweep.sh \
  --capture /tmp/room_debug_manifest.json \
  --spatial-channel-map <MAP_CSV> \
  --out-dir /tmp/replay_sweep
```

### Score a directory of labeled captures
```bash
bash yamnet-rust/tools/score_capture_dir.sh \
  --captures /tmp/known_angle_sessions \
  --spatial-channel-map <MAP_CSV> \
  --out-dir /tmp/capture_scores
```

The batch scorer reads both `known_angle_deg` and `spatial_channels` from each manifest when present. For UMA-16 captures, still pass your resolved `--spatial-channel-map` from `configs/channel_map_latest.json` so the replay uses the same channel order you validated on hardware.

### Aggregate a score directory into a ranked report
```bash
bash yamnet-rust/tools/replay_score_report.sh \
  --scores /tmp/capture_scores \
  --out-dir /tmp/capture_report
```

This report is the aggregate scorer: it ranks all scored runs by primary angle error first, then by tail error, jitter, stale rate, and accepted-rate tie-breakers, and it summarizes common reject reasons from the DoA CSV files.

### Summarize runtime logs for retained-source quality
```bash
cargo run --manifest-path yamnet-rust/Cargo.toml --bin runtime_log_report -- \
  --scores-dir /tmp/capture_scores \
  --require-multi-source-log \
  --report-json /tmp/capture_report/runtime_log_report.json \
  --report-text /tmp/capture_report/runtime_log_report.txt
```

This report summarizes retained-source counts, churn, primary source swaps, multi-source collapse, DoA status ratios, and silence-dominant custom-head activations from recognition CSV + DoA CSV + multi-source JSONL outputs.

### Estimate a spatial calibration artifact from a captured session
```bash
cd yamnet-rust && cargo run --release --bin spatial_calibrate_capture -- \
  --capture /tmp/room_debug_manifest.json \
  --output configs/spatial_calibration_latest.json \
  --mic-preset uma16 \
  --source-angle-deg 0
```

### Fixed-Source DoA Calibration Check
Keep a metronome or click track near the charging-port / USB side of the array and run:
```bash
cd yamnet-rust
tools/doa_fixed_source_check.sh
```

The script runs both `uma16` and `uma16-mirrored`, writes per-frame DoA CSV logs, and emits a `recommended_runtime_args.txt` file with the preferred preset and `--doa-offset-deg` if the fixed-source cluster is stable enough.
The summary now also includes DoA `status` counts and the top reject reasons so you can tell whether instability is coming from low confidence, jump guarding, low RMS, or insufficient valid pairs.

### Channel-to-Mic Mapping Helper (Tap Correlation)
Use this when you need to map physical mic positions to captured channel indices.

List devices:
```bash
cd yamnet-rust
cargo run --release --bin channel_corr_helper -- --list-input-devices
```

Run a UMA-16 mapping session (rounds prompt in order: `mic1`, `mic2`, ... `mic16`):
```bash
cd yamnet-rust
cargo run --release --bin channel_corr_helper -- \
  --input-device "uma" \
  --channels 16 \
  --rounds 16 \
  --sample-sec 1.2 \
  --countdown-sec 2.0 \
  --inter-round-sec 3.0 \
  --max-lag 64 \
  --enforce-one-to-one \
  --output-file configs/channel_map_latest.json
```

The helper prints per-channel RMS/peak plus pairwise lag/correlation each round, emits both strongest-per-round and final one-to-one mapping, and saves a JSON artifact with label-to-channel mapping.

Run a guided known-angle capture session with the same helper:
```bash
cd yamnet-rust
cargo run --release --bin channel_corr_helper -- \
  --session-mode known-angle-capture \
  --input-device "uma" \
  --channels 16 \
  --sample-sec 12 \
  --countdown-sec 2.0 \
  --inter-round-sec 2.0 \
  --angles-deg 0,15,30,45,60,75,90 \
  --capture-dir ../captures/known_angles \
  --capture-name-prefix uma16_voice \
  --capture-notes "stomach-height handheld;source={angle}deg;label={label}"
```

In `known-angle-capture` mode, the helper writes one replay manifest per prompted angle under `--capture-dir` and also writes a session artifact (`configs/known_angle_capture_latest.json` by default, or `--output-file` if set). `--capture-notes` supports `{angle}` and `{label}` placeholders, and if you pass `--labels` in this mode, the label count must match the angle count.

## Key CLI Flags

- `--inspect-model`: print ONNX I/O and exit.
- `--backend auto|onnx|rknn`: select runtime backend (`rknn` requires build with feature flag).
- `--rknn-model ../yamnet.rknn`: RKNN model path when using RKNN backend.
- `--ort-threads N`: tune ONNX intra-op threads.
- `--channel-mode first|average|auto` and `--channel-index N`: channel selection.
- `--list-input-devices`: list available input devices and exit.
- `--input-device <query>`: select input device by substring match (case-insensitive) or numeric index from `--list-input-devices`.
- `--input-gain G`: apply gain before inference/spatial processing (`1.0` is neutral).
- `--lenient-startup`: allow startup fallbacks instead of fail-fast checks.
- `--startup-silence-sec S`: startup RMS validation window (`0` disables).
- `--startup-silence-rms R`: startup minimum RMS threshold.
- `--detection-profile fast|balanced|accurate`: bundled speed vs responsiveness presets (`balanced` keeps the historical defaults).
- `--audio-profile clean|default|noisy`: bundled preprocessing presets for quieter vs noisier environments.
- `--hop-sec 0.48`: inference cadence (lower = more frequent updates, higher CPU).
- `--min-rms 0.0`: minimum RMS required to run inference (set `0` to always run).
- `--smooth-window`: score moving-average window.
- `--hysteresis-on`, `--hysteresis-off`: base class latching thresholds.
- `--custom-head-on`, `--custom-head-off`: custom-head latching thresholds.
- `--custom-head-threshold-source global|artifact`: choose global thresholds or artifact thresholds with fallback.
- `--custom-head-calibration off|artifact`: apply artifact Platt calibration or disable it at runtime.
- `--noise-alpha`, `--noise-reduction`, `--noise-update-rms`: preprocessing behavior.
- `--idle-hop-multiplier N`: in mono ONNX mode, run inference every `N`th eligible idle hop (`1` disables idle skipping).
- `--idle-onset-rms-ratio R`: disable idle skipping immediately on a fresh RMS rise.
- `--idle-active-hold-frames N`: keep full-rate mono inference for `N` inference frames after recent activity.
- `--capture-prefix /tmp/session`: record a one-shot live session to `/tmp/session_manifest.json` + raw float32 files.
- `--capture-sec S`: seconds of live audio to record when `--capture-prefix` is active.
- `--capture-label text`: optional label stored in one-shot capture manifests.
- `--capture-notes text`: optional notes stored in one-shot capture manifests.
- `--capture-known-angle-deg D`: optional known azimuth stored in one-shot capture manifests for later replay scoring.
- `--incident-capture on|off`: keep rolling pre-roll buffers and auto-save incident captures during live runs (`on` by default, replay runs ignore it).
- `--incident-capture-dir path/to/incidents`: directory used for auto-saved incident captures.
- `--incident-preroll-sec S`, `--incident-postroll-sec S`, `--incident-cooldown-sec S`: tune incident capture windows and trigger spacing.
- `--replay-capture /tmp/session_manifest.json`: replay a captured session instead of opening a microphone.
- `--replay-known-angle-deg D`: attach a known source azimuth to a replay run so the scorer can rank DoA changes offline.
- `--replay-score-file /tmp/replay_score.json`: write replay scoring summary JSON for later comparison/sweeps.
- `--recognition-log-file /tmp/recognition.csv`: write per-frame recognition diagnostics including shown labels, suppressed labels, and custom-head raw vs smoothed scores.
- `--multi-source on|off`: enable multi-source direction output when the runtime supports it.
- `--max-sources N`: cap the number of retained simultaneous directions.
- `--multi-source-log-file /tmp/multi-source.jsonl`: write structured per-frame multi-source candidates for debugging and merged live views.
- `--spatial-channels N`: enable spatial processing using the first `N` input channels (set `1` to disable).
- `--spatial-channel-map i0,i1,...`: optional channel reordering for spatial processing (maps `geometry_ch -> captured_ch`).
- `--mic-preset auto|default|uma16|uma16-mirrored|square4`: microphone geometry preset for DoA/beamforming.
- `--doa-sector full|front`: full-circle or front-hemisphere DoA search.
- `--doa-room-profile small|default|open`: bundled reflection-tuning presets for tight rooms vs more open spaces; default is `small`.
- `--doa-lag-mode xcorr|gcc-phat`: pairwise lag backend for spatial DoA; default is `gcc-phat`.
- `--doa-band-voting on|off`: enable/disable multi-band GCC-PHAT voting; default is `on`.
- `--doa-band-count N`: number of GCC-PHAT sub-bands used when band voting is enabled; default is `3`.
- `--doa-beam-scan on|off`: enable/disable delay-and-sum beam-scan refinement; default is `on`.
- `--doa-beam-scan-step-deg D`: angular step for beam-scan refinement; default is `5`.
- To isolate the older non-scan path during debugging, run with `--doa-beam-scan off`; to opt out of the small-room preset, run with `--doa-room-profile default` or `--doa-room-profile open`.
- `--doa-gcc-min-hz H`, `--doa-gcc-max-hz H`: band-limit GCC-PHAT lag estimation.
- `--doa-offset-deg D`: rotate DoA before display/output (aligns "forward" with your mount orientation).
- `--doa-min-rms R`: minimum RMS required before accepting a new DoA update.
- `--doa-min-confidence C`: minimum pair/search confidence required before accepting a new DoA update.
- `--doa-inlier-threshold-samples S`: pair-consensus tolerance during DoA refinement.
- `--doa-robust-err-scale-samples S`: robust loss scale for the DoA angle search.
- `--doa-smooth-alpha A`: DoA EMA smoothing on the unit circle (`0` disables, `0.8` stable, `0.95` very stable).
- `--doa-hold-frames N`: keep the last accepted DoA in `held` state for `N` rejected frames before switching the status to `stale` while preserving the last angle.
- `--doa-jump-guard-deg D`: guard against sudden weak-confidence angle jumps.
- `--doa-jump-confirm-frames N`: frames needed to confirm a guarded jump.
- `--doa-onset-rms-ratio R`: allow guarded jumps through on fresh onsets when RMS rises quickly (`<= 0` disables).
- `--doa-log-file /tmp/doa.csv`: write per-frame DoA diagnostics (`timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector`).
- `--spatial-calibration path/to/calibration.json`: apply saved per-channel gain/delay correction before DoA + beamforming.
- `--num-beams`: number of steered beams to infer and fuse (effective beams is `1` when spatial is disabled).
- `--beam-fusion max|max2mean|mean`: beam fusion strategy before smoothing/hysteresis.
- `--beam-batch on|off`: ONNX-only beam batching (multi-beam path); auto-disables on runtime/model incompatibility.
- `--pipeline`: enable mono async pipeline (FFT worker + inference worker) for ONNX non-spatial mode.
- `--pipeline-queue-depth N`: queue depth per stage when `--pipeline` is enabled.
- `--simulate-fft-delay-ms X`: add artificial FFT-stage delay to emulate slower hardware.
- `--simulate-inference-delay-ms X`: add artificial per-inference delay to emulate slower CPU/NPU.
- `--max7219-frame-file /tmp/max7219_frame.txt`: write arrow frames for a 2x2 MAX7219 matrix scaffold.
- `--max7219-bridge-file /path/to/bridge`: optional bridge endpoint (file/FIFO) for external MAX7219 writer process.
- `--max7219-bridge-physical-order TL,TR,BL,BR`: bridge daisy order from controller `DIN` side; applied only on Orange Pi runtime profile.
- `--max7219-health-file /tmp/max7219_health.txt`: write health/status counters for MAX7219 runtime path.

## Latency Summaries

Pipeline timing is dominated by a fixed model patch length (`0.96s`) and your hop size (`--hop-sec`).

- Decision cadence: `1 / hop_sec` (how often new outputs are produced).
- Cadence at common settings:
  - `--hop-sec 0.48` -> `~2.08` updates/sec
  - `--hop-sec 0.24` -> `~4.17` updates/sec
  - `--hop-sec 0.12` -> `~8.33` updates/sec
- First-detection latency budget (event onset -> first stable trigger):
  - Base inference contribution: usually `~0.48s` to `~0.96s` at `hop=0.48`
  - Add compute time per update: `FFT_ms + Inference_ms` from profiling
  - Add temporal stabilization delay: up to `(smooth_window - 1) * hop_sec`
  - Default example (`hop=0.48`, `smooth_window=4`): up to `~1.44s` extra smoothing delay

For direct stage timings, run with `--profile`:
```bash
cd yamnet-rust
cargo run --release -- --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/rescue_combined_head.json --hop-sec 0.48 --profile
```

Runtime prints:
- `FFT: <ms> | Inference: <ms>`

Use those values to tune for Orange Pi:
- Increase `--hop-sec` to lower CPU load.
- Reduce `--smooth-window` to reduce trigger lag.
- Tune `--ort-threads` to the smallest value that keeps up without queue drops.
- `--detection-profile fast` is the simplest low-effort speed pass for mono ONNX runs; it increases hop size, trims smoothing, and enables adaptive idle skipping.
- `--detection-profile accurate --audio-profile noisy` is a good starting point when you care more about recall/stability than CPU.
- Use `--capture-prefix` during live experiments so you can replay the same failure case offline while tuning DoA, calibration, and thresholds.
- Leave incident capture enabled during development runs so speech-like onsets, stale transitions, and geometry-vs-beam disagreements automatically leave a replayable artifact under `--incident-capture-dir`.
- When debugging direction, pair `--capture-prefix` with `--doa-log-file` and `--multi-source-log-file` so each replay shows whether the runtime stayed `fresh`, `held`, or `stale`, what the primary angle was, and which simultaneous source candidates were retained.
- Prefer storing `--capture-known-angle-deg` in controlled test captures so later replays and sweep scripts can resolve the ground-truth angle automatically.
- Use `--replay-known-angle-deg` plus `--replay-score-file` when you need to override or add a measured test angle manually.

Offline speed-pass (no microphone required):
```bash
cd yamnet-rust
cargo run --release --bin speed_pass -- --model ../yamnet_with_embeddings.onnx --hop-sec 0.48 --seconds 30 --batch-size 3 --summary-json /tmp/speed_pass_summary.json
```
The `--summary-json` artifact is machine-readable and keeps the run metadata, timing percentiles, and deadline-miss counters in one reusable file.

Simulated weaker hardware sweep:
```bash
cd yamnet-rust
tools/simulated_speed_pass.sh
```

### Linux `perf` Workflow (Orange Pi)

Record coarse counters (10s sample run):
```bash
cd yamnet-rust
perf stat -d --timeout 10000 ./target/release/yamnet-rust --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/rescue_combined_head.json --hop-sec 0.48 --profile
```

Record CPU profile (15s):
```bash
cd yamnet-rust
perf record -F 99 -g --timeout 15000 ./target/release/yamnet-rust --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/rescue_combined_head.json --hop-sec 0.48 --profile
perf report
```

Helper scripts:
- `yamnet-rust/tools/profile_orangepi.sh`: wraps ONNX run with `--profile` and optional `perf stat`/`perf record`.
- `yamnet-rust/tools/compare_backends.sh`: runs ONNX vs RKNN and prints stage timing summaries (requires RKNN build/runtime on-device).
- `yamnet-rust/tools/benchmark_modes.sh`: runs baseline/batched/pipeline mode matrix, can emit `speed_pass` JSON artifacts, and can gate against a baseline dir when `PERF_BASELINE_DIR` is set. For a no-mic local regression gate, run it from `yamnet-rust/` with `--speed-pass-only --perf-baseline-mode required --perf-baseline-dir perf_baselines/macbook-air-m4-20260531/speed_pass`.
- `yamnet-rust/src/bin/speed_pass_compare.rs`: compares `speed_pass --summary-json` artifacts and emits JSON/text reports suitable for regression gating.
- `yamnet-rust/tools/doa_fixed_source_check.sh`: runs `uma16` vs `uma16-mirrored` fixed-source captures and recommends a preset/offset from the DoA CSV logs.
- `yamnet-rust/tools/replay_score_sweep.sh`: sweeps a compact DoA tuning matrix over a replay capture and writes per-run score JSON plus summaries.
- `yamnet-rust/tools/score_capture_dir.sh`: batch-scores a directory of replay manifests, using each manifest's `known_angle_deg` and `spatial_channels` when present, rebuilding the current release binary by default, and writing per-run `multi_source.jsonl` alongside the legacy CSV outputs.
- `yamnet-rust/tools/replay_score_report.sh`: aggregates a scored directory into ranked best/worst runs plus reject-reason summaries from the DoA CSV logs.
- `yamnet-rust/tools/simulated_speed_pass.sh`: offline speed-pass matrix with synthetic delay scenarios and per-run JSON summaries under `LOG_DIR`.
- `yamnet-rust/src/bin/onnx_inference_bench.rs`: offline single-vs-batched ONNX benchmark harness with optional summary JSON.
- `yamnet-rust/src/bin/spatial_path_bench.rs`: offline spatial-path harness for copy/transpose/calibration/beam work, optionally including ONNX inference.
- `yamnet-rust/tools/run_anywhere.sh`: run the release binary from any working directory with sane defaults.
- `yamnet-rust/src/bin/orangepi_defaults_check.rs`: validates that Orange Pi launcher/env/bootstrap defaults stay aligned with the checked CLI/runtime contract.
- `yamnet-rust/src/bin/orangepi_preflight.rs`: validates required local files plus launcher/env/live-view/service alignment before a bootstrap or deploy step touches the board.
- `yamnet-rust/src/bin/runtime_log_report.rs`: summarizes recognition CSV + DoA CSV + multi-source JSONL into JSON/text reports for offline review.
- `yamnet-rust/src/bin/orangepi_live_view.rs`: Rust live-view binary that tails recognition/DoA/multi-source logs on the Orange Pi.
- `tools/orangepi/validate_orangepi_offline.sh`: one-command non-hardware gate for fmt/test/clippy, Orange Pi preflight/default checks, replay scoring, and runtime-log reporting.
- `tools/orangepi/run_known_angle_capture_roundtrip.sh`: runs a full Mac-to-Pi UMA-16 known-angle loop: channel-helper preflight, guided capture session, artifact pullback, local replay scoring, aggregate reporting, and runtime-log summaries.
- `yamnet-rust/docs/orangepi_validation.md`: reproducible validation checklist and test matrix.

## Current Heads in `yamnet-rust/models/`

- `distress_proxy_head.json`
- `human_vocalization_strict_head.json`
- `knock_tap_door_head.json`
- `rescue_combined_head.json`
- `human_rescue_head.json` (older single-head artifact)

`rescue_combined_head.json` currently targets:
- speech, mantra, chant
- whispering, sigh, gasp
- crying_baby, laughing
- door_wood_knock, door_wood_creaks
- clapping, footsteps
- stomach rumble (YAMNet class id 52, OR'd into the head at runtime)
- chopping/thwack family via YAMNet class ids:
  - 360: Chopping (food)
  - 432: Chop
  - 462: Whack, thwack

## Re-Train Custom Heads

### 1) Prepare data
ESC-50:
```bash
cd yamnet-rust
./tools/download_esc50.sh ../data/esc50
```

Mini speech commands (optional but used by rescue/human vocalization heads):
- place extracted files under `data/mini_speech_commands` in repo root.

FSD50K subset (recommended for `rescue_combined` whisper/sigh/gasp):
```bash
cd yamnet-rust
../yamnet-env/bin/python tools/download_fsd50k_subset.py --out-root ../data/fsd50k_subset --cache-root ../data/fsd50k_cache --labels Whispering,Sigh,Gasp --max-duration-sec 4.0
```

This exporter filters clip licenses to CC0 and CC-BY (any version). See `data/fsd50k_subset/MANIFEST.json` for provenance.

### 2) Export embeddings model (if needed)
```bash
cd yamnet-rust
../yamnet-env/bin/python tools/export_yamnet_with_embeddings.py --weights ../yamnet.h5 --output ../yamnet_with_embeddings.onnx
```

### 3) Train rescue_combined
Balanced default:
```bash
cd yamnet-rust
../yamnet-env/bin/python tools/train_custom_heads.py --esc50-root ../data/esc50 --speech-root ../data/mini_speech_commands --extra-audio-root ../data/fsd50k_subset --model-onnx ../yamnet_with_embeddings.onnx --output-dir models --heads rescue_combined
```

Heavier augmentation profile (higher compute, more robust positives in noise):
```bash
cd yamnet-rust
../yamnet-env/bin/python tools/train_custom_heads.py --esc50-root ../data/esc50 --speech-root ../data/mini_speech_commands --extra-audio-root ../data/fsd50k_subset --model-onnx ../yamnet_with_embeddings.onnx --output-dir models --heads rescue_combined --augment-copies 3 --mix-fire-aug 2 --negative-ratio 2.0 --hard-negative-boost 2.0 --max-speech-files 2500 --embed-batch-size 128 --progress-every 10000
```

### 4) Merge multiple existing heads (optional)
```bash
cd yamnet-rust
cargo run --release --bin merge_custom_heads -- --inputs models/human_vocalization_strict_head.json models/knock_tap_door_head.json models/distress_proxy_head.json --output models/rescue_combined_head.json --head-name rescue_combined --add-labels speech,mantra,chant,clapping,footsteps
```
The legacy `python3 tools/merge_custom_heads.py ...` entrypoint remains as a wrapper for existing scripts/operators.

For deployment, prefer the retrained `rescue_combined_head.json` from step 3.
The merge recipe is only a quick composition baseline and can broaden behavior.

### 5) Seed sweep + deterministic auto-promotion (recommended)
```bash
cd yamnet-rust
../yamnet-env/bin/python tools/seed_sweep_heads.py \
  --heads rescue_combined \
  --seeds 7079,8123,9461 \
  --esc50-root ../data/esc50 \
  --speech-root ../data/mini_speech_commands \
  --extra-audio-root ../data/fsd50k_subset \
  --extra-audio-root ../data/fsd50k_accuracy_pack \
  --label-pack-config configs/accuracy_pack_labels.yaml \
  --model-onnx ../yamnet_with_embeddings.onnx \
  --max-speech-files 2500 \
  --embed-batch-size 128 \
  --progress-every 10000 \
  --eval-seed 1388
```

This workflow:
- trains each seed candidate
- runs deterministic eval for each candidate
- promotes the best artifact to `models/<head>_head.json`
- updates `models/recommended_thresholds_post_changes.json`
- writes a detailed report under `models/seed_sweeps/`

## Latest Rescue Combined Training Snapshot

Latest promoted seed sweep (`2026-02-22`, eval seed `1388`, head `rescue_combined`):
- candidate seeds: `7079`, `8123`, `9461`
- winner: `9461`
- train-val metrics (`seed=9461`):
  - balanced_f1: `0.7634`
  - f1_pos: `0.6535`
- deterministic eval metrics (`seed=1388`):
  - balanced_f1: `0.7541`
  - f1_pos: `0.6543`
- promoted thresholds (`on/off`): `0.4075 / 0.2875`

## Orange Pi 5 Pro Notes

- Canonical docs for this path:
  - Stable procedure: `tools/orangepi/README.md`
  - Current board state and warnings: `tools/orangepi/HANDOFF.md`

- Current deployed-board login:
```bash
ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2
```

- Runtime service on the deployed board:
```bash
cargo run --manifest-path yamnet-rust/Cargo.toml --bin orangepi_preflight -- --mode service-install
./tools/orangepi/install_runtime_service.sh
ssh -i ~/.ssh/id_ed25519_orangepi orangepi@192.168.77.2 'sudo journalctl -u yamnet-orangepi.service -f'
```

- Board-specific bring-up notes and handoff:
  - `tools/orangepi/README.md`
  - `tools/orangepi/HANDOFF.md`
- Guided known-angle roundtrip from the Mac:
```bash
bash tools/orangepi/run_known_angle_capture_roundtrip.sh \
  --angles 0,15,30,45,60,75,90 \
  --labels voice_000,voice_015,voice_030,voice_045,voice_060,voice_075,voice_090
```
  - This script can run the channel-map helper preflight on the Pi, launch the helper-guided known-angle capture session over SSH, pull artifacts back locally, then run `score_capture_dir.sh`, `replay_score_report.sh`, and `cargo run --manifest-path yamnet-rust/Cargo.toml --bin runtime_log_report -- ...` automatically unless you pass `--skip-local-score` or `--skip-local-report`.

- Pre-hardware Orange Pi validation from the Mac:
```bash
bash tools/orangepi/validate_orangepi_offline.sh
```
  - This runs the non-hardware gate end-to-end, including replay scoring against the committed known-angle captures and a retained-source / DoA-stickiness quality report.
  - The replay/report phase now gates on `raw_output_lag_p90_deg <= 0` and `held_streak_p95_frames <= 0` for the committed artifact pack by default.
  - Latest successful baseline artifact: `/tmp/yamnet_orangepi_offline_validate_20260422_164518`
  - Override those when working with richer or noisier replay packs, for example:
```bash
bash tools/orangepi/validate_orangepi_offline.sh \
  --max-raw-output-lag-p90-deg 5 \
  --max-hold-streak-p95-frames 1 \
  --max-settle-p90-frames 2
```

- Build on-device when possible:
```bash
sudo apt-get update
sudo apt-get install -y libasound2-dev pkg-config
cd yamnet-rust
cargo run --release -- --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/rescue_combined_head.json --hop-sec 0.48
```

- RKNN build/run path (Orange Pi):
```bash
cd yamnet-rust
cargo build --release --features rknn
./target/release/yamnet-rust --backend rknn --rknn-model ../yamnet.rknn --class-map ../yamnet_class_map.csv --hop-sec 0.48
```

- Start with:
  - `--ort-threads 2` or `--ort-threads 4`
  - `--hop-sec 0.48`
  - `--smooth-window 4`
- Then tune for your latency/CPU budget.

## Python Surfaces Still in Repo

- `yamnet.py`: upstream-style TensorFlow model definition/reference file. It is not a supported runtime entrypoint.
- `yamnet-rust/tools/*.py` and `tools/orangepi/*.py`: training, deployment, and log-analysis tooling that still remains in Python.

The supported runtime path is Rust-only via `yamnet-rust`.

## Repo Layout

- `yamnet-rust/src/audio_capture.rs`: device capture, channel mode, queueing.
- `yamnet-rust/src/feature_extraction.rs`: STFT/mel/preprocessing pipeline.
- `yamnet-rust/src/inference.rs`: ONNX Runtime integration and output routing.
- `yamnet-rust/src/temporal.rs`: moving average + hysteresis.
- `yamnet-rust/src/custom_head.rs`: binary logistic head loader/scorer.
- `yamnet-rust/src/spatial.rs`: spatial filtering scaffold.
- `yamnet-rust/tools/`: model export + training + merge + seed-sweep scripts.
- `yamnet-rust/models/`: trained custom-head artifacts.

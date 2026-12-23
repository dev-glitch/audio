# YAMNet Rescue

Real-time, privacy-preserving firefighter victim location on edge hardware.

YAMNet Rescue listens for signs of human presence inside low-visibility
structure fires, estimates where a sound came from, and turns that result into a
stable directional signal for firefighters. It combines a low-latency Rust
inference pipeline, custom classifiers trained on YAMNet embeddings, a
16-channel microphone array, and an Orange Pi 5 Pro deployment path.

The project is designed for conditions where smoke defeats vision, victims may
be unable to call out continuously, and cloud connectivity cannot be assumed.
It recognizes speech and distress-adjacent sounds such as gasps, cries,
footsteps, and knocks while keeping inference on the device.

Created by a three-person student team at **Shaker High School** and implemented
through an agent-orchestrated workflow using OpenAI Codex.

## The Problem

Firefighters searching a burning home work against limited time, rapidly
changing conditions, unfamiliar layouts, and often near-zero visibility. The
[NFPA's 2023 fire-loss
report](https://www.nfpa.org/education-and-research/research/nfpa-research/fire-statistical-reports/fire-loss-in-the-united-states)
recorded 8.7 deaths per 1,000 reported one- and two-family home fires, a 16%
increase from the previous year and a 22% increase from 1980.

Visual and thermal tools are valuable, but a victim may be hidden behind an
obstruction or produce no clear silhouette. Sound provides another signal:
breathing, speech, movement, a knock, or an impact can reveal both human
presence and direction.

YAMNet Rescue explores a simple question:

> Can a low-cost, portable microphone array give firefighters an additional
> set of "ears" when their own senses are constrained?

The current repository implements the acoustic part of a broader handheld or
drone-mounted sensing concept. It does not yet implement infrared sensing, and
it is not presented as certified life-safety equipment.

## Recognition

- **Regional Semifinalist (New York)**, [Samsung Solve for Tomorrow](https://www.samsung.com/us/solvefortomorrow/)
- **Winner**, U.S. Department of Education CTE Momentum [**Your AI Horizons
  Challenge**](https://youraihorizons.ctemomentum.com/winners/)

These competitions recognize student-built technology that applies engineering
and AI to real community problems. YAMNet Rescue was developed to help
firefighters locate people who may be trapped, injured, obscured by smoke, or
unable to call out continuously.

## Development Approach

This project was created through an agent-orchestrated development workflow.
Dev Bhatia defined the problem, goals, and high-level direction, then directed
an iterative multi-agent implementation. GPT-5.3 Codex was the primary
implementation agent and produced the largest share of code changes, with
additional work by GPT-5.2 Codex.

## Team

- **Dev Bhatia — Technical Lead & Product Originator:** conceived the project,
  set its technical direction, and orchestrated the agent-driven
  implementation.
- **Prathik Gullapalli — Project Lead & Business Strategy:** led business
  analysis, use-case framing, and presentation and competition strategy.
- **Collin Fisk — CAD & Mechanical Design Contributor:** contributed CAD work
  and participated in product development.

## What Makes It Interesting

- **End-to-end edge AI:** capture, preprocessing, inference, temporal filtering,
  direction finding, and output all run locally.
- **Real deployment target:** the runtime and service tooling support an Orange
  Pi 5 Pro connected to a miniDSP UMA-16 microphone array.
- **Spatial audio:** GCC-PHAT/TDOA direction-of-arrival estimation, configurable
  microphone geometry, confidence gating, beam scanning, and delay-and-sum
  beamforming.
- **Task-specific transfer learning:** custom logistic heads operate on
  1,024-dimensional YAMNet embeddings to detect rescue-relevant audio.
- **Production-minded runtime:** bounded queues, buffer reuse, async inference
  with synchronous fallback, startup validation, latency counters, and
  structured logs.
- **Reproducible field tuning:** capture/replay tooling, known-angle scoring,
  channel calibration, parameter sweeps, and retained validation summaries.
- **Hardware feedback:** direction buckets can drive a 2x2 MAX7219 LED matrix as
  a simple visual pointer for responders.

## System Overview

```mermaid
flowchart LR
    A["UMA-16 microphone array"] --> B["Audio capture and ring buffer"]
    B --> C["Resample and log-mel features"]
    C --> D["YAMNet ONNX inference"]
    D --> E["521 AudioSet classes"]
    D --> F["1,024-d embeddings"]
    F --> G["Custom rescue heads"]
    B --> H["GCC-PHAT / TDOA"]
    H --> I["Direction and beam steering"]
    E --> J["Smoothing and hysteresis"]
    G --> J
    I --> J
    J --> K["Terminal, logs, and LED direction display"]
```

At runtime, the system:

1. Captures mono or interleaved multichannel microphone audio.
2. Resamples to 16 kHz and computes YAMNet-compatible log-mel features.
3. Runs ONNX inference for AudioSet scores and optional embeddings.
4. Applies custom rescue heads to the embeddings.
5. Estimates direction of arrival and steers delay-and-sum beams when spatial
   audio is enabled.
6. Stabilizes detections with moving averages, hysteresis, confidence gates,
   and jump rejection.
7. Emits human-readable output plus recognition, direction, and multi-source
   logs for offline analysis.

## Quick Start

### Prerequisites

- A recent stable Rust toolchain
- A working input audio device
- Linux: ALSA development headers and `pkg-config`

On Debian/Ubuntu:

```bash
sudo apt-get install -y libasound2-dev pkg-config
```

The ONNX models, AudioSet class map, and current custom-head artifacts are
included in the repository.

### Build

```bash
git clone https://github.com/dev-glitch/audio.git
cd audio/yamnet-rust
cargo build --release
```

### Run Base YAMNet

```bash
cargo run --release -- \
  --model ../yamnet.onnx \
  --class-map ../yamnet_class_map.csv \
  --hop-sec 0.48
```

### Run the Rescue Classifier

```bash
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --custom-head models/rescue_combined_head.json \
  --hop-sec 0.48
```

Use `cargo run --release -- --help` for the full runtime surface, including
audio-device selection, detection profiles, spatial processing, capture/replay,
logging, and display output.

## Orange Pi + UMA-16

The embedded target combines:

- Orange Pi 5 Pro
- miniDSP UMA-16 USB microphone array
- Optional 2x2 MAX7219 LED matrix
- A systemd-managed Rust runtime

A representative live command is:

```bash
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --custom-head models/rescue_combined_head.json \
  --input-device uma \
  --mic-preset uma16 \
  --spatial-channels 16 \
  --num-beams 3 \
  --hop-sec 0.48
```

For board provisioning, cross-compilation, service installation, preflight
checks, and the currently validated field configuration, see:

- [`tools/orangepi/README.md`](tools/orangepi/README.md)
- [`yamnet-rust/docs/orangepi_validation.md`](yamnet-rust/docs/orangepi_validation.md)

## Custom Rescue Heads

Base YAMNet recognizes 521 AudioSet classes. This project adds small binary
classifiers on top of YAMNet's embeddings so the runtime can focus on
rescue-relevant signals without retraining the full network.

The current head set covers combinations of:

- Speech, whispering, sighing, gasping, and crying
- Knocks, taps, creaks, clapping, and footsteps
- Other human-presence and distress proxies

Heads support per-model calibration, smoothing, hysteresis, recommended
thresholds, and small logistic ensembles. If embeddings are unavailable or an
artifact has the wrong dimensions, the runtime disables that head rather than
silently producing invalid scores.

The latest promoted `rescue_combined` training snapshot records:

| Metric | Value |
| --- | ---: |
| Deterministic evaluation balanced F1 | `0.7541` |
| Deterministic evaluation positive-class F1 | `0.6543` |
| Promoted on/off thresholds | `0.4075 / 0.2875` |

These figures are development-set measurements, not a claim of performance in
every rescue environment. Dataset selection, noise, room acoustics, microphone
placement, and threshold choice all affect real-world behavior.

Training and evaluation tools live in [`yamnet-rust/tools/`](yamnet-rust/tools/).
The supported live runtime is Rust; Python remains for model export, dataset
preparation, training, and analysis.

## Capture, Replay, and Validate

Real-room audio can be captured once and replayed through the same inference
path. This makes spatial tuning repeatable instead of relying on live,
hard-to-compare tests.

Capture a labeled session:

```bash
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --input-device uma \
  --spatial-channels 16 \
  --capture-prefix /tmp/room_debug \
  --capture-sec 12 \
  --capture-label voice_front_30deg \
  --capture-known-angle-deg 30
```

Replay and score it:

```bash
cargo run --release -- \
  --model ../yamnet_with_embeddings.onnx \
  --class-map ../yamnet_class_map.csv \
  --spatial-channels 16 \
  --replay-capture /tmp/room_debug_manifest.json \
  --replay-known-angle-deg 30 \
  --replay-score-file /tmp/replay_score.json
```

The repository also includes tools for scoring capture directories, sweeping
direction-finding parameters, comparing runtime modes, generating aggregate
reports, and checking committed performance baselines.

## Engineering and Validation

The project treats embedded inference as a systems problem, not only a model
demo:

- Preallocated hot-path buffers and sparse mel-filter projection reduce
  repeated work.
- Ring-buffer ingestion and overflow counters make backpressure visible.
- ONNX Runtime thread counts and graph optimization are explicit.
- Spatial async inference falls back synchronously if submission fails.
- Startup checks catch channel mismatches and near-silent capture.
- Structured recognition, DoA, latency, and multi-source logs support
  post-run analysis.
- Release builds use LTO, one codegen unit, symbol stripping, and
  abort-on-panic.

Run the core checks:

```bash
cd yamnet-rust
cargo fmt --check
cargo test
cargo clippy --all-targets -- -D warnings
```

Run the non-hardware Orange Pi gate:

```bash
bash tools/orangepi/validate_orangepi_offline.sh
```

Performance methodology and retained baselines are documented in
[`yamnet-rust/docs/perf_baseline.md`](yamnet-rust/docs/perf_baseline.md).

## Repository Map

| Path | Purpose |
| --- | --- |
| `yamnet-rust/src/` | Rust capture, inference, spatial audio, filtering, logging, and display runtime |
| `yamnet-rust/src/bin/` | Calibration, profiling, reporting, preflight, and hardware utilities |
| `yamnet-rust/models/` | Versioned custom-head artifacts and recommended thresholds |
| `yamnet-rust/tools/` | Training, evaluation, replay, conversion, and benchmark tooling |
| `tools/orangepi/` | Orange Pi provisioning, deployment, service, and field-validation workflows |
| `artifacts/` | Validation summaries; raw recordings and machine logs are excluded for privacy |
| `yamnet.py` | TensorFlow reference definition; not the supported runtime |

## Current Scope

YAMNet Rescue is a research and engineering prototype, not certified
life-safety equipment. It estimates dominant and candidate sound directions,
but it is not a full source-separation system. Reverberation, overlapping
sources, distance, background noise, and microphone geometry can all degrade
results.

The repository intentionally exposes confidence, stale-state, rejection, and
queue-health signals so failures can be measured rather than hidden.

## Documentation

- [Orange Pi deployment](tools/orangepi/README.md)
- [Orange Pi validation matrix](yamnet-rust/docs/orangepi_validation.md)
- [Performance baseline](yamnet-rust/docs/perf_baseline.md)
- [Python/Rust ownership boundary](yamnet-rust/docs/python_surface_ownership.md)

## Acknowledgments

This project builds on
[YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet),
Google's pretrained AudioSet event classifier, and uses ONNX Runtime for local
inference. Training workflows use public audio datasets subject to their
respective licenses; dataset download tooling preserves or records provenance
where supported.

## Usage and Rights

This repository is privately shared for evaluation and portfolio review. No
license is granted; all rights are reserved. No permission is granted to use,
copy, modify, distribute, sublicense, or sell the source without prior written
permission.

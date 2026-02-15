# YAMNet Rust: Newbie Code Walkthrough

This guide explains what each Rust source file does and how data moves through the app.

## Big picture

The runtime does this in a loop:

1. Capture audio from one or more microphones.
2. Split audio into model-sized chunks.
3. Convert chunks into log-mel features.
4. Run inference (YAMNet + optional custom heads).
5. Smooth predictions over time.
6. Render output to terminal and optional hardware display.

## Source file map

- `src/main.rs`
  - Entry point for CLI parsing, runtime setup, and main processing loop.
  - Wires together capture, feature extraction, inference, temporal smoothing, and display.

- `src/lib.rs`
  - Public module exports and shared constants (sample rate, STFT sizes, mel settings).

- `src/audio_capture.rs`
  - Microphone/device handling and stream callbacks.
  - Produces PCM samples that downstream code consumes.

- `src/feature_extraction.rs`
  - DSP pipeline for STFT and mel filterbank projection.
  - Produces the model input tensor in log-mel space.

- `src/inference.rs`
  - ONNX Runtime session loading and model execution glue.
  - Turns features into class scores.

- `src/classifier.rs`
  - Label handling and score postprocessing logic.
  - Helps map model outputs to user-facing class names.

- `src/custom_head.rs`
  - Optional custom classifier head loading and evaluation.
  - Enables project-specific tasks on top of base embeddings/scores.

- `src/temporal.rs`
  - Time smoothing/aggregation utilities.
  - Reduces flicker in frame-to-frame predictions.

- `src/spatial.rs`
  - Multi-mic geometry, TDOA/DOA estimation, and beamforming helpers.
  - Supports direction-aware processing when multichannel input is available.

- `src/display.rs`
  - Terminal/visual formatting helpers for presenting predictions.

- `src/max7219.rs`
  - Driver logic for MAX7219 LED display output.

- `src/rknn_runtime.rs`
  - Optional RKNN backend support when the `rknn` Cargo feature is enabled.

## Data flow details

- Capture stage:
  - Audio arrives as floating-point PCM samples.
  - Multichannel streams stay separated by channel when needed.

- Chunking stage:
  - Samples are grouped into fixed windows sized for the model.
  - The chunk size is based on constants in `src/lib.rs`.

- Feature stage:
  - Each chunk is windowed and transformed with STFT.
  - FFT magnitudes are projected into mel bands.
  - Log scaling is applied to stabilize the numeric range.

- Inference stage:
  - Feature tensors are fed to model runtime sessions.
  - Raw output scores are converted into class probabilities/confidences.

- Temporal stage:
  - Consecutive frame outputs are smoothed.
  - This improves user-facing stability.

- Output stage:
  - Final class predictions are printed and optionally sent to LED hardware.

## How to read the heavily-commented code

Every code line now has a `// Newbie note:` comment before it.

Use this pattern when reading:

1. Read the comment line first.
2. Read the code line under it.
3. Group a few lines at a time as one mini-step.
4. Jump to call sites in `main.rs` to see where each helper is used.

## Suggested learning order

1. `src/lib.rs` for constants and module map.
2. `src/main.rs` for overall control flow.
3. `src/audio_capture.rs` and `src/feature_extraction.rs` for input + DSP.
4. `src/inference.rs` and `src/classifier.rs` for model output handling.
5. `src/temporal.rs` and `src/display.rs` for postprocessing/presentation.
6. `src/spatial.rs` for advanced multichannel direction logic.

# YAMNet Rust Audio Classifier

A high-performance, real-time audio classifier written in Rust. Optimized for **Orange Pi 5 Pro** (RK3588) and **MiniDSP UMA-16** microphone arrays.

This project ports the TensorFlow/Keras [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) model to pure Rust using **ONNX Runtime**, with SIMD optimizations for ARM64.

---

## 🚀 Key Features
- **Fast**: Zero-allocation hot path, optimized for Cortex-A76 NEON.
- **Hardware Optimized**: Automatic 16-channel beamforming (averaging) for UMA-16.
- **Custom Heads**: Supports training small, task-specific classifiers (e.g., "Human Rescue") on top of YAMNet embeddings.
- **Cross-Platform**: Runs on macOS and Linux (Orange Pi / Raspberry Pi).

## 🛠️ Quick Start

### 1. Prerequisites
- **Rust**: Install via `rustup` (stable).
- **Hardware**: MiniDSP UMA-16 or any USB microphone.

### 2. Build & Run (macOS / Local)
```bash
git clone https://github.com/dev-glitch/audio.git
cd audio/yamnet-rust

# Build release binary (~10s)
cargo build --release

# Run with default model
./target/release/yamnet-rust --model ../yamnet.onnx
```

### 3. Run on Orange Pi 5 Pro
**Recommended:** Build directly on the Pi to avoid cross-compilation linking issues with ALSA.

1.  **Transfer code to Pi**:
    ```bash
    rsync -avz --exclude 'target' ./yamnet-rust orangepi@<pi-ip>:~/
    scp ../yamnet.onnx orangepi@<pi-ip>:~/
    ```
2.  **Install dependencies (on Pi)**:
    ```bash
    sudo apt-get install libasound2-dev
    ```
3.  **Build & Run**:
    ```bash
    cd yamnet-rust
    cargo run --release -- --model ../yamnet.onnx
    ```

---

## 🧠 Advanced Usage

### 16-Channel UMA-16 Support
The app automatically detects 16-channel input (48kHz) and performs:
- **Beamforming**: Averages all channels to reduce noise.
- **Resampling**: Linear interpolation from 48kHz → 16kHz (YAMNet native rate).

### Custom "Rescue" Head
You can train a custom classifier on top of YAMNet embeddings to detect specific sounds (e.g., specific alarm, shouting).

1.  **Export Model with Embeddings**:
    ```bash
    cd yamnet-rust
    ../yamnet-env/bin/python tools/export_yamnet_with_embeddings.py --weights ../yamnet.h5 --output ../yamnet_with_embeddings.onnx
    ```
2.  **Train Head (Example with ESC-50)**:
    ```bash
    ../yamnet-env/bin/python tools/train_custom_head.py --esc50-root ../data/esc50 --model-onnx ../yamnet_with_embeddings.onnx --output-json models/human_rescue_head.json
    ```
3.  **Run with Custom Head**:
    ```bash
    cargo run --release -- --model ../yamnet_with_embeddings.onnx --custom-head models/human_rescue_head.json
    ```

---

## 📂 Project Structure
- `yamnet-rust/`: The main Rust application.
- `yamnet-rust/src/`: Source code (Audio capture, Feature extraction, Inference).
- `yamnet-rust/tools/`: Python scripts for exporting models and training custom heads.
- `yamnet.onnx`: The standard YAMNet model.

---

## 🐍 Legacy Python Demo (Deprecated)
The original Python demo is still available but not optimized for the Orange Pi.

**Setup**:
```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy sounddevice tflite-runtime
```

**Run**:
```bash
python listen2.py
```

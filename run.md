# YAMNet Rust - Quick Start Guide

Follow these steps to run the YAMNet real-time audio classifier after a system restart.

## 1. Connect Hardware
Ensure your **MiniDSP UMA-16** (or other microphone) is plugged into the USB port.

## 2. Navigate to Project
Open your terminal and go to the project directory:
```bash
cd "/Users/devbhatia/models/research/audioset/yamnet/yamnet-rust"
```

## 3. Build the Application
This will compile the optimized release version (takes ~10 seconds on first run after restart):
```bash
cargo build --release
```

## 4. Run the Classifier
Execute the binary with the model and class map paths.

### For macOS (Local Testing)
```bash
./target/release/yamnet-rust --model ../yamnet_with_embeddings.onnx --class-map ../yamnet_class_map.csv --custom-head models/human_rescue_head.json --hop-sec 0.48 --num-beams 1
```

### Inspect model I/O (check embeddings output)
```bash
cargo run --release -- --model ../yamnet_with_embeddings.onnx --inspect-model
```

## 5. Train a custom rescue head (ESC-50 bootstrap)
The commands below generate an ONNX with embeddings, download ESC-50, and train a binary `human_vocalization` head:
```bash
# from yamnet-rust/
../yamnet-env/bin/python tools/export_yamnet_with_embeddings.py --weights ../yamnet.h5 --output ../yamnet_with_embeddings.onnx
./tools/download_esc50.sh ../data/esc50
../yamnet-env/bin/python tools/train_custom_head.py --esc50-root ../data/esc50 --model-onnx ../yamnet_with_embeddings.onnx --output-json models/human_rescue_head.json
```
Note: ESC-50 does not contain true talking/whisper classes, so this is only a bootstrap model for noisy-human-vocalization detection.

### For Orange Pi 5 Pro
**Recommended:** Build directly on the Orange Pi. Cross-compiling from macOS requires complex setup (Docker/ALSA headers).

1. **Transfer Source Code**:
   Use `rsync` or `scp` to copy the project to your Orange Pi:
   ```bash
   # Run this on your Mac
   rsync -avz --exclude 'target' ./yamnet-rust orangepi@<pi-ip-address>:~/
   scp ../yamnet.onnx ../yamnet_class_map.csv orangepi@<pi-ip-address>:~/
   ```

2. **Build & Run on Pi**:
   SSH into the Pi `ssh orangepi@<pi-ip-address>` and run:
   ```bash
   cd yamnet-rust
   # Install ALSA dev headers (required for audio)
   sudo apt-get install libasound2-dev
   
   cargo run --release -- --model ../yamnet_with_embeddings.onnx --custom-head models/human_rescue_head.json --hop-sec 0.48 --num-beams 1
   ```

## Troubleshooting

### "No input device available"
Ensure your mic is recognized by the OS. On macOS, check System Settings > Sound > Input.
On Linux (Orange Pi), run `arecord -l` to list capture devices.

### Cross-Compilation Error (pkg-config)
If you see `pkg-config has not been configured...`, it's because macOS lacks the Linux audio libraries (ALSA).
**Fix:** Build directly on the Orange Pi (see above).

# YAMNet Audio Demo

This repo wraps the official [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) audio-classification model in a tiny, real-time demo that listens to your microphone, runs a standalone `yamnet.tflite` interpreter, and highlights user-defined sound classes.

## What’s here
- `yamnet.py`: Keras model architecture and waveform-to-log-mel pipeline matching the TensorFlow reference implementation (requires the `features` helper from upstream YAMNet).
- `listen2.py`: Real-time application that builds a log-mel patch, feeds it to `yamnet.tflite`, and prints confidence-ranked predictions plus priority alerts for a small set of target sounds.
- `yamnet.tflite`, `yamnet.h5`, `yamnet_class_map.csv`: Pretrained weights and class metadata used by the demo.
- `yamnet-env/`: Python virtual environment; activate it if you want to run the demo with the curated interpreter/executables.

## Setup
1. Create/activate a Python 3.9+ environment if you prefer not to use `yamnet-env`:
   ```sh
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install runtime dependencies:
   ```sh
   pip install numpy sounddevice
   pip install tflite-runtime  # or tensorflow
   ```
3. (Optional) Confirm that `yamnet.tflite` and `yamnet_class_map.csv` are in the repo root.

## Running the demo
```sh
python listen2.py
```
The script listens indefinitely (Ctrl+C to stop) and prints target alerts when configured classes exceed `TARGET_THRESHOLD` along with overall top-5 predictions.

## Notes
- If you want to train or inspect the raw model, use `yamnet.py` with the missing `features` helper from the upstream TensorFlow repo; the demo only depends on the `.tflite` binary.
- Adjust thresholds and target class IDs in `listen2.py` to tune alerts for your environment.

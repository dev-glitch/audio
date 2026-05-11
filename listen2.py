#!/usr/bin/env python3
"""
Real-time audio classification using YAMNet TFLite
Listens to microphone and prints detected sounds with confidence
"""

import numpy as np
import time
from collections import deque
import csv

# ==========================================
# CONFIGURATION
# ==========================================
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.96  # seconds (YAMNet patch size)
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
CONFIDENCE_THRESHOLD = 0.15  # Minimum confidence to display
TOP_K = 5  # Number of top predictions to show

# Target classes to highlight
TARGET_CLASSES = {
    418: "🚨 SCREAM",
    37: "😤 BREATHING", 
    448: "⌨️  TYPING",
    0: "🗣️  SPEECH",
    494: "🔇 SILENCE",
}
TARGET_THRESHOLD = 0.1  # Lower threshold for target classes

# ==========================================
# FEATURE EXTRACTION (Mel Spectrogram)
# ==========================================
STFT_WINDOW_SEC = 0.025
STFT_HOP_SEC = 0.010
MEL_BANDS = 64
MEL_MIN_HZ = 125.0
MEL_MAX_HZ = 7500.0
LOG_OFFSET = 0.001
PATCH_FRAMES = 96

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def create_mel_filterbank(n_fft):
    num_fft_bins = n_fft // 2 + 1
    mel_min = hz_to_mel(MEL_MIN_HZ)
    mel_max = hz_to_mel(MEL_MAX_HZ)
    mel_points = np.linspace(mel_min, mel_max, MEL_BANDS + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0, SAMPLE_RATE / 2, num_fft_bins)
    
    filterbank = np.zeros((MEL_BANDS, num_fft_bins), dtype=np.float32)
    for i in range(MEL_BANDS):
        lower, center, upper = hz_points[i], hz_points[i+1], hz_points[i+2]
        for j, freq in enumerate(fft_freqs):
            if lower <= freq <= center:
                filterbank[i, j] = (freq - lower) / (center - lower)
            elif center <= freq <= upper:
                filterbank[i, j] = (upper - freq) / (upper - center)
    return filterbank

def audio_to_spectrogram(waveform, mel_filterbank, n_fft, hop_length, window):
    """Convert audio waveform to log-mel spectrogram patch."""
    # Ensure float32 and correct length
    waveform = waveform.astype(np.float32)
    if len(waveform) < CHUNK_SAMPLES:
        waveform = np.pad(waveform, (0, CHUNK_SAMPLES - len(waveform)))
    else:
        waveform = waveform[:CHUNK_SAMPLES]
    
    # STFT
    pad_length = n_fft // 2
    waveform_padded = np.pad(waveform, (pad_length, pad_length), mode='reflect')
    
    num_frames = PATCH_FRAMES
    
    itemsize = waveform_padded.itemsize
    strides = (hop_length * itemsize, itemsize)
    shape = (num_frames, n_fft)

    frames = np.lib.stride_tricks.as_strided(waveform_padded, shape=shape, strides=strides)
    windowed_frames = frames * window
    spectrogram = np.abs(np.fft.rfft(windowed_frames, axis=1)).astype(np.float32)
    
    # Apply mel filterbank and log
    mel_spec = np.dot(spectrogram, mel_filterbank.T)
    log_mel = np.log(mel_spec + LOG_OFFSET)
    
    return log_mel.reshape(1, PATCH_FRAMES, MEL_BANDS).astype(np.float32)

# ==========================================
# INFERENCE
# ==========================================
def classify(interpreter, input_details, output_details, spectrogram):
    """Run inference and return predictions."""
    interpreter.set_tensor(input_details[0]['index'], spectrogram)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

# ==========================================
# DISPLAY
# ==========================================
def format_predictions(predictions, class_names):
    """Format predictions for display."""
    lines = []
    
    # Check target classes first
    target_alerts = []
    for idx, label in TARGET_CLASSES.items():
        if predictions[idx] >= TARGET_THRESHOLD:
            target_alerts.append(f"{label}: {predictions[idx]*100:5.1f}%")
    
    if target_alerts:
        lines.append(">>> " + " | ".join(target_alerts))
    
    # Top-K predictions
    top_indices = np.argpartition(predictions, -TOP_K)[-TOP_K:]
    top_indices = top_indices[np.argsort(predictions[top_indices])[::-1]]
    top_preds = []
    for idx in top_indices:
        conf = predictions[idx]
        if conf >= CONFIDENCE_THRESHOLD:
            name = class_names.get(idx, f"class_{idx}")
            # Truncate long names
            if len(name) > 25:
                name = name[:22] + "..."
            top_preds.append(f"{name}: {conf*100:5.1f}%")
    
    if top_preds:
        lines.append("    " + " | ".join(top_preds))
    
    return "\n".join(lines) if lines else None

# ==========================================
# LOAD CLASS NAMES
# ==========================================
def load_class_names(csv_path='yamnet_class_map.csv'):
    try:
        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)
            return {int(row[0]): row[2] for row in reader}
    except:
        return {}

# ==========================================
# MAIN LOOP
# ==========================================
def main():
    # ==========================================
    # AUDIO SETUP
    # ==========================================
    try:
        import sounddevice as sd
        print(f"Audio backend: sounddevice")
        try:
            print(f"Default input device: {sd.query_devices(kind='input')['name']}")
        except Exception as e:
            print(f"WARNING: Could not query default input device: {e}")
            try:
                print("Available devices:")
                print(sd.query_devices())
            except Exception as e2:
                print(f"WARNING: Could not list devices either: {e2}")
    except ImportError:
        print("ERROR: sounddevice not installed")
        print("Run: pip install sounddevice")
        exit(1)

    # ==========================================
    # TFLITE SETUP
    # ==========================================
    try:
        import tflite_runtime.interpreter as tflite
        print("TFLite backend: tflite_runtime")
    except ImportError:
        import tensorflow.lite as tflite
        print("TFLite backend: tensorflow.lite")

    interpreter = tflite.Interpreter(model_path="yamnet.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"Model loaded: {input_details[0]['shape']}")

    class_names = load_class_names()
    print(f"Loaded {len(class_names)} class names")

    win_length = int(STFT_WINDOW_SEC * SAMPLE_RATE)
    hop_length = int(STFT_HOP_SEC * SAMPLE_RATE)
    n_fft = 2 ** int(np.ceil(np.log2(win_length)))
    window = np.hanning(n_fft).astype(np.float32)
    mel_filterbank = create_mel_filterbank(n_fft)

    print("\n" + "="*60)
    print("🎤 YAMNET REAL-TIME AUDIO CLASSIFIER")
    print("="*60)
    print(f"Listening... (Ctrl+C to stop)")
    print(f"Chunk: {CHUNK_DURATION}s | Threshold: {CONFIDENCE_THRESHOLD*100:.0f}%")
    print("-"*60)
    
    audio_buffer = deque(maxlen=CHUNK_SAMPLES)
    
    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Audio status: {status}")
        # Add samples to buffer
        audio_buffer.extend(indata[:, 0])
    
    # Start audio stream
    try:
        stream_ctx = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype=np.float32,
            blocksize=int(SAMPLE_RATE * 0.1),  # 100ms blocks
            callback=audio_callback,
        )
    except Exception as e:
        print(f"\nERROR: Failed to open microphone stream: {e}")
        print("If you're on macOS, ensure your terminal/IDE has Microphone permission.")
        print("Also verify an input device exists and supports the requested sample rate (16 kHz).")
        return

    with stream_ctx:
        last_process_time = time.time()
        
        try:
            while True:
                current_time = time.time()
                
                # Process every CHUNK_DURATION seconds
                if current_time - last_process_time >= CHUNK_DURATION:
                    if len(audio_buffer) >= CHUNK_SAMPLES:
                        # Get audio chunk
                        audio_chunk = np.array(audio_buffer, dtype=np.float32)[-CHUNK_SAMPLES:]
                        
                        # Skip if too quiet (silence detection)
                        rms = np.sqrt(np.mean(audio_chunk ** 2))
                        
                        # Convert to spectrogram and classify
                        spectrogram = audio_to_spectrogram(audio_chunk, mel_filterbank, n_fft, hop_length, window)
                        predictions = classify(interpreter, input_details, output_details, spectrogram)
                        
                        # Display results
                        timestamp = time.strftime("%H:%M:%S")
                        output = format_predictions(predictions, class_names)
                        
                        if output:
                            print(f"\n[{timestamp}] (RMS: {rms:.4f})")
                            print(output)
                        else:
                            # Show silence indicator
                            print(f"[{timestamp}] (quiet)", end='\r')
                    
                    last_process_time = current_time
                
                time.sleep(0.05)  # Small sleep to reduce CPU usage
                
        except KeyboardInterrupt:
            print("\n\nStopped.")

if __name__ == "__main__":
    main()

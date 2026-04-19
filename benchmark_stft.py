import numpy as np
import time

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.96
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
STFT_WINDOW_SEC = 0.025
STFT_HOP_SEC = 0.010
WIN_LENGTH = int(STFT_WINDOW_SEC * SAMPLE_RATE)
HOP_LENGTH = int(STFT_HOP_SEC * SAMPLE_RATE)
N_FFT = 2 ** int(np.ceil(np.log2(WIN_LENGTH)))
WINDOW = np.hanning(N_FFT).astype(np.float32)
PATCH_FRAMES = 96

waveform = np.random.randn(CHUNK_SAMPLES).astype(np.float32)
pad_length = N_FFT // 2
waveform_padded = np.pad(waveform, (pad_length, pad_length), mode='reflect')

def original_stft():
    num_frames = PATCH_FRAMES
    spectrogram = np.zeros((num_frames, N_FFT // 2 + 1), dtype=np.float32)

    for i in range(num_frames):
        start = i * HOP_LENGTH
        frame = waveform_padded[start:start + N_FFT] * WINDOW
        spectrogram[i] = np.abs(np.fft.rfft(frame))
    return spectrogram

def vectorized_stft():
    from numpy.lib.stride_tricks import sliding_window_view
    frames = sliding_window_view(waveform_padded, window_shape=N_FFT)[::HOP_LENGTH][:PATCH_FRAMES]
    return np.abs(np.fft.rfft(frames * WINDOW, axis=-1))

# check correctness
assert np.allclose(original_stft(), vectorized_stft())

# benchmark
N = 1000

t0 = time.time()
for _ in range(N):
    original_stft()
t1 = time.time()

t2 = time.time()
for _ in range(N):
    vectorized_stft()
t3 = time.time()

print(f"Original: {(t1 - t0) * 1000 / N:.2f} ms/call")
print(f"Vectorized: {(t3 - t2) * 1000 / N:.2f} ms/call")

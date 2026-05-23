import numpy as np
import time

SAMPLE_RATE = 16000
MEL_BANDS = 64
MEL_MIN_HZ = 125.0
MEL_MAX_HZ = 7500.0

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def original_create_mel_filterbank(n_fft):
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

def optimized_create_mel_filterbank(n_fft):
    num_fft_bins = n_fft // 2 + 1
    mel_min = hz_to_mel(MEL_MIN_HZ)
    mel_max = hz_to_mel(MEL_MAX_HZ)
    mel_points = np.linspace(mel_min, mel_max, MEL_BANDS + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0, SAMPLE_RATE / 2, num_fft_bins)

    lower = hz_points[:-2, np.newaxis]
    center = hz_points[1:-1, np.newaxis]
    upper = hz_points[2:, np.newaxis]
    freqs = fft_freqs[np.newaxis, :]

    lower_slope = (freqs - lower) / (center - lower)
    upper_slope = (upper - freqs) / (upper - center)

    filterbank = np.maximum(0, np.minimum(lower_slope, upper_slope)).astype(np.float32)
    return filterbank

n_fft = 512

# Check correctness
orig = original_create_mel_filterbank(n_fft)
opt = optimized_create_mel_filterbank(n_fft)

if np.allclose(orig, opt):
    print("Correctness check passed!")
else:
    print("Correctness check failed!")

# Benchmark
start = time.time()
for _ in range(100):
    original_create_mel_filterbank(n_fft)
orig_time = time.time() - start

start = time.time()
for _ in range(100):
    optimized_create_mel_filterbank(n_fft)
opt_time = time.time() - start

print(f"Original time: {orig_time:.5f}s")
print(f"Optimized time: {opt_time:.5f}s")
print(f"Speedup: {orig_time / opt_time:.2f}x")

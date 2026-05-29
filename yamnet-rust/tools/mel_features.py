import numpy as np

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_mel_filterbank(sample_rate: float, n_fft: int, mel_bands: int, mel_min_hz: float, mel_max_hz: float) -> np.ndarray:
    fft_bins = n_fft // 2 + 1
    mel_min = hz_to_mel(mel_min_hz)
    mel_max = hz_to_mel(mel_max_hz)
    mel_points = np.linspace(mel_min, mel_max, mel_bands + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, fft_bins)

    fb = np.zeros((mel_bands, fft_bins), dtype=np.float32)
    for i in range(mel_bands):
        low, center, high = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        left = (fft_freqs >= low) & (fft_freqs <= center)
        right = (fft_freqs > center) & (fft_freqs <= high)
        if center > low:
            fb[i, left] = (fft_freqs[left] - low) / (center - low)
        if high > center:
            fb[i, right] = (high - fft_freqs[right]) / (high - center)
    return fb

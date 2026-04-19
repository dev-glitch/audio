import numpy as np
import listen2

def test_audio_to_spectrogram():
    listen2.CHUNK_SAMPLES = int(listen2.SAMPLE_RATE * listen2.CHUNK_DURATION)
    listen2.N_FFT = 2 ** int(np.ceil(np.log2(listen2.WIN_LENGTH)))

    waveform = np.random.randn(listen2.CHUNK_SAMPLES).astype(np.float32)
    spec = listen2.audio_to_spectrogram(waveform)

    assert spec.shape == (1, listen2.PATCH_FRAMES, listen2.MEL_BANDS)
    assert not np.any(np.isnan(spec))

test_audio_to_spectrogram()
print("Success!")

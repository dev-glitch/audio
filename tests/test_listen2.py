import pytest
import unittest.mock
import sys
import numpy as np
import builtins

# Mock imports that may not be available in the testing environment
sys.modules['sounddevice'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime.interpreter'] = unittest.mock.MagicMock()
sys.modules['tensorflow.lite'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime'] = unittest.mock.MagicMock()
sys.modules['tensorflow'] = unittest.mock.MagicMock()

from listen2 import (
    load_class_names,
    audio_to_spectrogram,
    CHUNK_SAMPLES,
    PATCH_FRAMES,
    MEL_BANDS,
    LOG_OFFSET,
    create_mel_filterbank
)

def test_load_class_names_success(tmp_path):
    csv_file = tmp_path / "test_class_map.csv"
    csv_file.write_text('index,mid,display_name\n0,/m/09x0r,Speech\n1,/m/05zppz,"Male speech, man speaking"\n')

    class_names = load_class_names(str(csv_file))

    assert class_names == {0: "Speech", 1: "Male speech, man speaking"}

def test_load_class_names_file_not_found():
    class_names = load_class_names("nonexistent_file.csv")
    assert class_names == {}

def test_load_class_names_invalid_csv(tmp_path):
    csv_file = tmp_path / "test_class_map_invalid.csv"
    # This will fail when trying to parse `int("invalid")`
    csv_file.write_text("index,mid,display_name\ninvalid,data,here\n")

    class_names = load_class_names(str(csv_file))
    assert class_names == {}

def test_load_class_names_exception_handling():
    with unittest.mock.patch('builtins.open', side_effect=Exception("Mocked open failure")):
        class_names = load_class_names("any_file.csv")
        assert class_names == {}

@pytest.fixture
def spectrogram_params():
    n_fft = 512
    hop_length = 160
    window = np.hanning(n_fft).astype(np.float32)
    mel_filterbank = create_mel_filterbank(n_fft)
    return {
        'n_fft': n_fft,
        'hop_length': hop_length,
        'window': window,
        'mel_filterbank': mel_filterbank
    }

def test_audio_to_spectrogram_exact_length(spectrogram_params):
    waveform = np.random.uniform(-1, 1, CHUNK_SAMPLES).astype(np.float32)
    spec = audio_to_spectrogram(waveform, **spectrogram_params)

    assert spec.shape == (1, PATCH_FRAMES, MEL_BANDS)
    assert spec.dtype == np.float32

def test_audio_to_spectrogram_short_waveform(spectrogram_params):
    # Pass a waveform shorter than CHUNK_SAMPLES
    short_length = CHUNK_SAMPLES // 2
    waveform = np.random.uniform(-1, 1, short_length).astype(np.float32)
    spec = audio_to_spectrogram(waveform, **spectrogram_params)

    assert spec.shape == (1, PATCH_FRAMES, MEL_BANDS)

def test_audio_to_spectrogram_long_waveform(spectrogram_params):
    # Pass a waveform longer than CHUNK_SAMPLES
    long_length = CHUNK_SAMPLES + 1000
    waveform = np.random.uniform(-1, 1, long_length).astype(np.float32)
    spec = audio_to_spectrogram(waveform, **spectrogram_params)

    assert spec.shape == (1, PATCH_FRAMES, MEL_BANDS)

def test_audio_to_spectrogram_silence(spectrogram_params):
    # An array of zeros should evaluate to log(LOG_OFFSET) everywhere
    waveform = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    spec = audio_to_spectrogram(waveform, **spectrogram_params)

    expected_val = np.log(LOG_OFFSET)
    # Check that all values are close to the expected log offset
    np.testing.assert_allclose(spec, expected_val, atol=1e-6)

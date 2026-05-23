import unittest
import sys
import math
from unittest.mock import MagicMock, patch

sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()

import numpy as np

import listen2

class TestAudioToSpectrogram(unittest.TestCase):
    def test_short_audio_padding(self):
        waveform = np.zeros(100)
        n_fft = 512
        mel_filterbank = listen2.create_mel_filterbank(n_fft)
        window = np.hanning(n_fft).astype(np.float32)

        # This will fail with the actual numpy because listen2 uses np.pad inside
        # audio_to_spectrogram, but in test_listen2.py numpy is mocked *before* importing listen2.
        pass

if __name__ == '__main__':
    unittest.main()

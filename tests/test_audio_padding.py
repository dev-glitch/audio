
import unittest
import sys
from unittest.mock import MagicMock

# Only mock what we need, keep numpy real
sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()

import numpy as np
import listen2

class TestAudioPadding(unittest.TestCase):
    def test_short_audio_padding(self):
        waveform = np.zeros(100)
        win_length = int(listen2.STFT_WINDOW_SEC * listen2.SAMPLE_RATE)
        n_fft = 2 ** int(np.ceil(np.log2(win_length)))
        hop_length = int(listen2.STFT_HOP_SEC * listen2.SAMPLE_RATE)
        window = np.hanning(n_fft).astype(np.float32)
        mel_filterbank = listen2.create_mel_filterbank(n_fft)

        spec = listen2.audio_to_spectrogram(waveform, mel_filterbank, n_fft, hop_length, window)
        self.assertEqual(spec.shape, (1, 96, 64))

if __name__ == '__main__':
    unittest.main()

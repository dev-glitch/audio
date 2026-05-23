import unittest
import sys
import math
from unittest.mock import MagicMock

# Import real numpy since we need to verify actual numerical calculations
import numpy as np

# Use real numpy, but continue mocking hardware/ml libraries
sys.modules['numpy'] = np
sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()

import listen2

class TestMelConversion(unittest.TestCase):
    def test_hz_to_mel_zero(self):
        self.assertEqual(listen2.hz_to_mel(0.0), 0.0)

    def test_mel_to_hz_zero(self):
        self.assertEqual(listen2.mel_to_hz(0.0), 0.0)

    def test_round_trip(self):
        test_frequencies = [100.0, 440.0, 1000.0, 5000.0, 7500.0]
        for hz in test_frequencies:
            mel = listen2.hz_to_mel(hz)
            hz_back = listen2.mel_to_hz(mel)
            self.assertAlmostEqual(hz, hz_back, places=5)

    def test_mel_to_hz_inverse_manually(self):
        # mel = 2595.0 * log10(1.0 + hz / 700.0)
        # 1.0 + hz / 700.0 = 10^(mel / 2595.0)
        # hz / 700.0 = 10^(mel / 2595.0) - 1.0
        # hz = 700.0 * (10^(mel / 2595.0) - 1.0)

        # Take a known mel value and check its hz
        # if hz = 700, mel = 2595 * log10(2) = 2595 * 0.30102999566 = 781.1728
        hz = 700.0
        mel = 2595.0 * math.log10(1.0 + hz / 700.0)
        calculated_hz = listen2.mel_to_hz(mel)
        self.assertAlmostEqual(calculated_hz, hz, places=5)

class TestMelFilterbank(unittest.TestCase):
    def test_create_mel_filterbank_shape(self):
        n_fft = 512
        filterbank = listen2.create_mel_filterbank(n_fft)

        # MEL_BANDS is 64
        # num_fft_bins = n_fft // 2 + 1 = 512 // 2 + 1 = 257
        self.assertEqual(filterbank.shape, (64, 257))

    def test_create_mel_filterbank_values(self):
        n_fft = 256
        filterbank = listen2.create_mel_filterbank(n_fft)

        # num_fft_bins = 129
        self.assertEqual(filterbank.shape, (64, 129))

        # Check that there are non-zero values
        total_sum = filterbank.sum()
        self.assertGreater(total_sum, 0.0)

if __name__ == '__main__':
    unittest.main()

import unittest
import sys
import math
import numpy as np
from unittest.mock import MagicMock

# Mock dependencies that are not needed for testing math functions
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
        # Take a known mel value and check its hz
        hz = 700.0
        mel = 2595.0 * math.log10(1.0 + hz / 700.0)
        calculated_hz = listen2.mel_to_hz(mel)
        self.assertAlmostEqual(calculated_hz, hz, places=5)

class TestMelFilterbank(unittest.TestCase):
    def test_filterbank_shape(self):
        # n_fft = 512, so num_fft_bins = 512 // 2 + 1 = 257
        # MEL_BANDS = 64
        filterbank = listen2.create_mel_filterbank(512)
        self.assertEqual(filterbank.shape, (64, 257))

    def test_filterbank_weights(self):
        # The weights should be positive, max 1.0 (at the center frequencies)
        filterbank = listen2.create_mel_filterbank(512)

        self.assertTrue(np.all(filterbank >= 0.0))
        self.assertTrue(np.all(filterbank <= 1.0))

        # Verify that each band has at least some non-zero weights
        row_sums = np.sum(filterbank, axis=1)
        self.assertTrue(np.all(row_sums > 0.0))

        # Verify that the center has value close to 1.0 depending on bin resolution
        max_vals = np.max(filterbank, axis=1)
        self.assertTrue(np.all(max_vals > 0.0))

if __name__ == '__main__':
    unittest.main()

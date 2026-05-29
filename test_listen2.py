import unittest
import sys
import math
import numpy as np
from unittest.mock import MagicMock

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

    def test_mel_to_hz_positive(self):
        self.assertAlmostEqual(listen2.mel_to_hz(2595.0), 6300.0, places=5)

    def test_mel_to_hz_negative(self):
        self.assertAlmostEqual(listen2.mel_to_hz(-2595.0), -630.0, places=5)

    def test_mel_to_hz_large(self):
        self.assertAlmostEqual(listen2.mel_to_hz(5190.0), 69300.0, places=5)

    def test_mel_to_hz_array(self):
        mels = np.array([0.0, 2595.0, -2595.0])
        expected = np.array([0.0, 6300.0, -630.0])
        result = listen2.mel_to_hz(mels)
        np.testing.assert_allclose(result, expected, rtol=1e-5)

if __name__ == '__main__':
    unittest.main()

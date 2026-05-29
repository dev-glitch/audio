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

    def test_hz_to_mel_explicit_values(self):
        # 700 Hz => mel = 2595 * log10(1 + 700/700) = 2595 * log10(2) = 2595 * 0.30102999566 = 781.1728...
        self.assertAlmostEqual(listen2.hz_to_mel(700.0), 781.17, places=2)
        # 1000 Hz => mel = 2595 * log10(1 + 1000/700) = 2595 * log10(17/7) ~= 999.985...
        self.assertAlmostEqual(listen2.hz_to_mel(1000.0), 999.99, places=2)

    def test_hz_to_mel_vectorized(self):
        hz_array = np.array([0.0, 700.0, 1000.0])
        mel_array = listen2.hz_to_mel(hz_array)
        self.assertEqual(mel_array.shape, (3,))
        self.assertAlmostEqual(mel_array[0], 0.0, places=2)
        self.assertAlmostEqual(mel_array[1], 781.17, places=2)
        self.assertAlmostEqual(mel_array[2], 999.99, places=2)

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

if __name__ == '__main__':
    unittest.main()

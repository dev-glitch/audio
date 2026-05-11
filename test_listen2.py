import unittest
import sys
import math
from unittest.mock import MagicMock

# Mock numpy before importing listen2
mock_np = MagicMock()
mock_np.log10.side_effect = lambda x: math.log10(x)
sys.modules['numpy'] = mock_np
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

import tempfile
import os
import csv
from unittest.mock import patch

class TestLoadClassNames(unittest.TestCase):
    def test_load_valid_file(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False, newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'mid', 'display_name'])
            writer.writerow(['0', '/m/09x0r', 'Speech'])
            writer.writerow(['418', '/m/04qvw', 'Scream'])
            temp_path = f.name

        try:
            class_names = listen2.load_class_names(temp_path)
            self.assertEqual(class_names, {0: 'Speech', 418: 'Scream'})
        finally:
            os.remove(temp_path)

    def test_load_missing_file(self):
        class_names = listen2.load_class_names('non_existent_file.csv')
        self.assertEqual(class_names, {})

    def test_load_malformed_file(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("not a csv\njust some random text\n")
            temp_path = f.name

        try:
            class_names = listen2.load_class_names(temp_path)
            self.assertEqual(class_names, {})
        finally:
            os.remove(temp_path)

if __name__ == '__main__':
    unittest.main()

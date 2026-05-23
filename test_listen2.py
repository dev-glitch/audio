import unittest
import sys
import math
from unittest.mock import MagicMock

class MockArray(list):
    def __getitem__(self, key):
        if isinstance(key, (list, MockArray)):
            return MockArray([super(MockArray, self).__getitem__(i) for i in key])
        elif isinstance(key, slice):
            return MockArray(super(MockArray, self).__getitem__(key))
        return super(MockArray, self).__getitem__(key)

def mock_argpartition(a, kth):
    return MockArray(sorted(range(len(a)), key=lambda i: a[i]))

def mock_argsort(a):
    return MockArray(sorted(range(len(a)), key=lambda i: a[i]))

# Mock numpy before importing listen2
mock_np = MagicMock()
mock_np.log10.side_effect = lambda x: math.log10(x)
mock_np.argpartition = mock_argpartition
mock_np.argsort = mock_argsort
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


class TestFormatPredictions(unittest.TestCase):
    def setUp(self):
        # Save original configs
        self.orig_target_classes = listen2.TARGET_CLASSES
        self.orig_target_threshold = listen2.TARGET_THRESHOLD
        self.orig_top_k = listen2.TOP_K
        self.orig_confidence_threshold = listen2.CONFIDENCE_THRESHOLD

        # Set test configs
        listen2.TARGET_CLASSES = {0: "Speech", 1: "Dog"}
        listen2.TARGET_THRESHOLD = 0.5
        listen2.TOP_K = 2
        listen2.CONFIDENCE_THRESHOLD = 0.3

    def tearDown(self):
        # Restore configs
        listen2.TARGET_CLASSES = self.orig_target_classes
        listen2.TARGET_THRESHOLD = self.orig_target_threshold
        listen2.TOP_K = self.orig_top_k
        listen2.CONFIDENCE_THRESHOLD = self.orig_confidence_threshold

    def test_target_alert(self):
        predictions = MockArray([0.6, 0.1, 0.2, 0.3, 0.4])
        class_names = {0: "Speech", 1: "Dog", 2: "Cat", 3: "Car", 4: "Bird"}
        result = listen2.format_predictions(predictions, class_names)
        self.assertIsNotNone(result)
        self.assertIn(">>> Speech:  60.0%", result)
        # Top predictions: index 0 (0.6), index 4 (0.4)
        self.assertIn("Speech:  60.0%", result)
        self.assertIn("Bird:  40.0%", result)

    def test_top_k_predictions(self):
        predictions = MockArray([0.1, 0.2, 0.8, 0.9, 0.05])
        class_names = {0: "Speech", 1: "Dog", 2: "Cat", 3: "Car", 4: "Bird"}
        result = listen2.format_predictions(predictions, class_names)
        self.assertIsNotNone(result)
        self.assertNotIn(">>>", result)
        self.assertIn("Car:  90.0%", result)
        self.assertIn("Cat:  80.0%", result)

    def test_empty_predictions(self):
        predictions = MockArray([0.1, 0.2, 0.05, 0.1, 0.05])
        class_names = {0: "Speech", 1: "Dog", 2: "Cat", 3: "Car", 4: "Bird"}
        result = listen2.format_predictions(predictions, class_names)
        self.assertIsNone(result)

    def test_truncate_long_names(self):
        predictions = MockArray([0.1, 0.2, 0.8, 0.9, 0.05])
        class_names = {
            0: "Speech",
            1: "Dog",
            2: "Cat with a very long name that exceeds twenty five characters",
            3: "Car",
            4: "Bird"
        }
        result = listen2.format_predictions(predictions, class_names)
        self.assertIsNotNone(result)
        self.assertNotIn("Cat with a very long name that exceeds twenty five characters", result)
        self.assertIn("Cat with a very long n...:  80.0%", result)


if __name__ == '__main__':
    unittest.main()

import unittest
import sys
import math
from unittest.mock import MagicMock

# Mock numpy before importing listen2
mock_np = MagicMock()

class MockArray(list):
    def __getitem__(self, key):
        if hasattr(key, '__iter__') and not isinstance(key, str):
            return MockArray([self[i] for i in key])
        if isinstance(key, slice):
            return MockArray(super().__getitem__(key))
        return super().__getitem__(key)

def mock_argpartition(arr, kth):
    return MockArray(sorted(range(len(arr)), key=lambda i: arr[i]))

def mock_argsort(arr):
    return MockArray(sorted(range(len(arr)), key=lambda i: arr[i]))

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

if __name__ == '__main__':
    unittest.main()

class TestFormatPredictions(unittest.TestCase):
    def setUp(self):
        self.class_names = {0: "Speech", 1: "Scream", 2: "Dog", 3: "Cat", 4: "Very Long Class Name That Should Be Truncated"}
        # Patch the target classes configuration in listen2 so tests are deterministic and independent of config changes
        self.original_target_classes = listen2.TARGET_CLASSES
        self.original_top_k = listen2.TOP_K
        self.original_target_threshold = listen2.TARGET_THRESHOLD
        self.original_confidence_threshold = listen2.CONFIDENCE_THRESHOLD

        listen2.TARGET_CLASSES = {0: "🗣️ SPEECH", 1: "🚨 SCREAM"}
        listen2.TARGET_THRESHOLD = 0.1
        listen2.CONFIDENCE_THRESHOLD = 0.15
        listen2.TOP_K = 2

    def tearDown(self):
        listen2.TARGET_CLASSES = self.original_target_classes
        listen2.TOP_K = self.original_top_k
        listen2.TARGET_THRESHOLD = self.original_target_threshold
        listen2.CONFIDENCE_THRESHOLD = self.original_confidence_threshold

    def test_format_predictions_empty(self):
        # All below threshold
        predictions = MockArray([0.05, 0.05, 0.1, 0.1, 0.1])
        output = listen2.format_predictions(predictions, self.class_names)
        self.assertIsNone(output)

    def test_format_predictions_target_alert(self):
        # Target classes triggered
        predictions = MockArray([0.2, 0.15, 0.0, 0.0, 0.0])
        output = listen2.format_predictions(predictions, self.class_names)
        self.assertIsNotNone(output)
        self.assertIn(">>> 🗣️ SPEECH:  20.0% | 🚨 SCREAM:  15.0%", output)
        self.assertIn("    Speech:  20.0% | Scream:  15.0%", output)

    def test_format_predictions_top_k(self):
        # Non-target classes triggered
        predictions = MockArray([0.0, 0.0, 0.8, 0.9, 0.0])
        output = listen2.format_predictions(predictions, self.class_names)
        self.assertIsNotNone(output)
        self.assertNotIn(">>>", output)
        self.assertIn("Cat:  90.0% | Dog:  80.0%", output)
        # Check that it doesn't include 0
        self.assertNotIn("Speech", output)

    def test_format_predictions_truncation(self):
        # Very long class name
        predictions = MockArray([0.0, 0.0, 0.0, 0.0, 0.9])
        output = listen2.format_predictions(predictions, self.class_names)
        self.assertIsNotNone(output)
        self.assertIn("Very Long Class Name T...:  90.0%", output)
        self.assertEqual(len("Very Long Class Name T..."), 25)

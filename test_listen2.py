import unittest
import sys
import math
from unittest.mock import MagicMock

# Mock numpy before importing listen2
class MockArray(list):
    def __getitem__(self, item):
        if isinstance(item, (list, tuple, type(self))):
            return type(self)([self[i] for i in item])
        if isinstance(item, slice):
            return type(self)(super().__getitem__(item))
        return super().__getitem__(item)

mock_np = MagicMock()
mock_np.log10.side_effect = lambda x: math.log10(x)
mock_np.argpartition.side_effect = lambda arr, kth: MockArray(sorted(range(len(arr)), key=lambda i: arr[i]))
mock_np.argsort.side_effect = lambda arr: MockArray(sorted(range(len(arr)), key=lambda i: arr[i]))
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
        # Save globals
        self.orig_target_classes = listen2.TARGET_CLASSES
        self.orig_top_k = listen2.TOP_K
        self.orig_confidence_threshold = listen2.CONFIDENCE_THRESHOLD
        self.orig_target_threshold = listen2.TARGET_THRESHOLD

        # Override globals for tests
        listen2.TARGET_CLASSES = {}
        listen2.TOP_K = 1
        listen2.CONFIDENCE_THRESHOLD = 0.15
        listen2.TARGET_THRESHOLD = 0.1

    def tearDown(self):
        # Restore globals
        listen2.TARGET_CLASSES = self.orig_target_classes
        listen2.TOP_K = self.orig_top_k
        listen2.CONFIDENCE_THRESHOLD = self.orig_confidence_threshold
        listen2.TARGET_THRESHOLD = self.orig_target_threshold

    def test_short_class_name(self):
        predictions = MockArray([0.1, 0.9])
        class_names = {0: "dog", 1: "cat"}

        result = listen2.format_predictions(predictions, class_names)
        self.assertEqual(result, "    cat:  90.0%")

    def test_long_class_name_truncation(self):
        predictions = MockArray([0.1, 0.9])
        long_name = "this is a very very very long class name indeed"
        class_names = {0: "dog", 1: long_name}

        result = listen2.format_predictions(predictions, class_names)
        expected_name = long_name[:22] + "..."
        self.assertEqual(result, f"    {expected_name}:  90.0%")


if __name__ == '__main__':
    unittest.main()

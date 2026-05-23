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

class TestInference(unittest.TestCase):
    def test_classify(self):
        # Create a mock interpreter
        interpreter_mock = MagicMock()

        # Configure get_tensor to return a batch of predictions
        # e.g., output shape is [1, num_classes]
        mock_predictions = [0.1, 0.8, 0.1]
        interpreter_mock.get_tensor.return_value = [mock_predictions]

        # Setup mock inputs and outputs details
        input_details = [{'index': 42}]
        output_details = [{'index': 99}]

        # Dummy spectrogram data
        spectrogram = "fake_spectrogram_data"

        # Call the classify function
        result = listen2.classify(interpreter_mock, input_details, output_details, spectrogram)

        # Verify the interpreter methods were called with the correct arguments
        interpreter_mock.set_tensor.assert_called_once_with(42, "fake_spectrogram_data")
        interpreter_mock.invoke.assert_called_once()
        interpreter_mock.get_tensor.assert_called_once_with(99)

        # Verify the returned result is the first element of the tensor output
        self.assertEqual(result, mock_predictions)

if __name__ == '__main__':
    unittest.main()

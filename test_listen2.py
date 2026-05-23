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

class TestClassify(unittest.TestCase):
    def test_classify(self):
        # Create a mock interpreter
        mock_interpreter = MagicMock()

        # Setup mock details and input spectrogram
        mock_input_details = [{'index': 0}]
        mock_output_details = [{'index': 1}]
        mock_spectrogram = "mock_spectrogram_data"

        # Setup return value for get_tensor
        expected_output = "mock_predictions"
        # get_tensor should return a list/array with the expected output as the first element
        mock_interpreter.get_tensor.return_value = [expected_output]

        # Call the classify function
        result = listen2.classify(mock_interpreter, mock_input_details, mock_output_details, mock_spectrogram)

        # Verify the interactions and output
        mock_interpreter.set_tensor.assert_called_once_with(0, mock_spectrogram)
        mock_interpreter.invoke.assert_called_once()
        mock_interpreter.get_tensor.assert_called_once_with(1)
        self.assertEqual(result, expected_output)

if __name__ == '__main__':
    unittest.main()

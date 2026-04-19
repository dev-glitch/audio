import sys
import unittest
from unittest.mock import MagicMock
import numpy as np

# Mock external dependencies to allow importing listen2.py
sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()
sys.modules['tensorflow'] = MagicMock()
sys.modules['tensorflow.lite'] = MagicMock()

# Setup tflite mock behavior specifically
mock_tflite = MagicMock()
mock_interpreter = MagicMock()
# Provide a valid input shape so interpreter initialization passes
mock_interpreter.get_input_details.return_value = [{'shape': [1, 2, 3]}]
mock_tflite.Interpreter.return_value = mock_interpreter
sys.modules['tensorflow.lite'] = mock_tflite
sys.modules['tflite_runtime.interpreter'] = mock_tflite

import listen2

class TestHzToMel(unittest.TestCase):
    def test_zero_hz(self):
        """Test that 0 Hz converts to 0 mel."""
        self.assertEqual(listen2.hz_to_mel(0.0), 0.0)

    def test_positive_hz(self):
        """Test a positive Hz value."""
        # The formula is 2595.0 * np.log10(1.0 + hz / 700.0)
        # So for 700 Hz, it should be 2595.0 * log10(2)
        expected = 2595.0 * np.log10(2.0)
        self.assertAlmostEqual(listen2.hz_to_mel(700.0), expected, places=5)

    def test_numpy_array(self):
        """Test with a numpy array of frequencies."""
        hz_arr = np.array([0.0, 700.0])
        expected = np.array([0.0, 2595.0 * np.log10(2.0)])
        result = listen2.hz_to_mel(hz_arr)
        np.testing.assert_allclose(result, expected)

if __name__ == '__main__':
    unittest.main()

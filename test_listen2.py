import numpy as np
import unittest
import sys
from unittest.mock import MagicMock

# Mock dependencies to avoid ImportErrors and hardware requirements
sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()
sys.modules['tensorflow.lite'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()

# Setup tflite mock behavior before import to ensure script loads properly
tflite_mock = sys.modules['tflite_runtime.interpreter']
interpreter_mock = MagicMock()
# Provide realistic shapes for YAMNet
interpreter_mock.get_input_details.return_value = [{'shape': [1, 96, 64], 'index': 0}]
interpreter_mock.get_output_details.return_value = [{'index': 0}]
tflite_mock.Interpreter.return_value = interpreter_mock

import listen2

class TestAudioToSpectrogram(unittest.TestCase):
    def setUp(self):
        self.expected_shape = (1, listen2.PATCH_FRAMES, listen2.MEL_BANDS)

    def test_correct_length(self):
        """Test with an array exactly the size of CHUNK_SAMPLES."""
        waveform = np.ones(listen2.CHUNK_SAMPLES)
        spectrogram = listen2.audio_to_spectrogram(waveform)
        self.assertEqual(spectrogram.shape, self.expected_shape)
        self.assertEqual(spectrogram.dtype, np.float32)

    def test_short_length(self):
        """Test with an array shorter than CHUNK_SAMPLES (should be padded)."""
        waveform = np.ones(listen2.CHUNK_SAMPLES // 2)
        spectrogram = listen2.audio_to_spectrogram(waveform)
        self.assertEqual(spectrogram.shape, self.expected_shape)
        self.assertEqual(spectrogram.dtype, np.float32)

    def test_long_length(self):
        """Test with an array longer than CHUNK_SAMPLES (should be truncated)."""
        waveform = np.ones(listen2.CHUNK_SAMPLES * 2)
        spectrogram = listen2.audio_to_spectrogram(waveform)
        self.assertEqual(spectrogram.shape, self.expected_shape)
        self.assertEqual(spectrogram.dtype, np.float32)

    def test_empty_array(self):
        """Test with an empty array (should be padded with zeros)."""
        waveform = np.array([])
        spectrogram = listen2.audio_to_spectrogram(waveform)
        self.assertEqual(spectrogram.shape, self.expected_shape)
        self.assertEqual(spectrogram.dtype, np.float32)

    def test_dtype_conversion(self):
        """Test with integer data (should be converted to float32)."""
        waveform = np.ones(listen2.CHUNK_SAMPLES, dtype=np.int16)
        spectrogram = listen2.audio_to_spectrogram(waveform)
        self.assertEqual(spectrogram.shape, self.expected_shape)
        self.assertEqual(spectrogram.dtype, np.float32)

if __name__ == '__main__':
    unittest.main()

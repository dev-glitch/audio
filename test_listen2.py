import unittest
import sys
from unittest.mock import MagicMock, patch
import numpy as np
from collections import deque

# Mock out required modules that require hardware or special environment
sys.modules['sounddevice'] = MagicMock()
sys.modules['tflite_runtime'] = MagicMock()
sys.modules['tflite_runtime.interpreter'] = MagicMock()

# Now we can import the script safely
import listen2

class TestListen2(unittest.TestCase):
    def test_process_audio_chunk_empty_buffer(self):
        # Provide buffer smaller than CHUNK_SAMPLES
        buffer = deque(maxlen=listen2.CHUNK_SAMPLES)
        buffer.extend(np.zeros(100))
        # Should return early without crashing or calling down
        listen2.process_audio_chunk(buffer)

    @patch('listen2.classify')
    @patch('listen2.audio_to_spectrogram')
    def test_process_audio_chunk_full_buffer(self, mock_spectrogram, mock_classify):
        # Provide full buffer
        buffer = deque(maxlen=listen2.CHUNK_SAMPLES)
        buffer.extend(np.zeros(listen2.CHUNK_SAMPLES))

        # Mock returns
        mock_spectrogram.return_value = np.zeros((1, 96, 64))
        mock_classify.return_value = np.zeros(521)

        # Test function executes successfully
        listen2.process_audio_chunk(buffer)

        # Assertions
        mock_spectrogram.assert_called_once()
        mock_classify.assert_called_once()

    @patch('listen2.sd.InputStream')
    def test_setup_audio_stream_success(self, mock_stream):
        # Mock valid stream setup
        mock_stream.return_value = "stream_ctx_mock"

        # Callback mock
        cb = lambda x: None

        # Test setup
        result = listen2.setup_audio_stream(cb)

        # Assertions
        self.assertEqual(result, "stream_ctx_mock")
        mock_stream.assert_called_once()

    @patch('listen2.sd.InputStream', side_effect=Exception("Hardware Error"))
    def test_setup_audio_stream_failure(self, mock_stream):
        # Callback mock
        cb = lambda x: None

        # Expect None returned gracefully without crash
        result = listen2.setup_audio_stream(cb)

        # Assertions
        self.assertIsNone(result)

if __name__ == '__main__':
    unittest.main()

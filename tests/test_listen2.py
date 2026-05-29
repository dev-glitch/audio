import pytest
import unittest.mock
import sys
import numpy as np

# Mock imports that may not be available in the testing environment
sys.modules['sounddevice'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime.interpreter'] = unittest.mock.MagicMock()
sys.modules['tensorflow.lite'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime'] = unittest.mock.MagicMock()
sys.modules['tensorflow'] = unittest.mock.MagicMock()

from listen2 import load_class_names, format_predictions
import listen2
import builtins

def test_load_class_names_success(tmp_path):
    csv_file = tmp_path / "test_class_map.csv"
    csv_file.write_text('index,mid,display_name\n0,/m/09x0r,Speech\n1,/m/05zppz,"Male speech, man speaking"\n')

    class_names = load_class_names(str(csv_file))

    assert class_names == {0: "Speech", 1: "Male speech, man speaking"}

def test_load_class_names_file_not_found():
    class_names = load_class_names("nonexistent_file.csv")
    assert class_names == {}

def test_load_class_names_invalid_csv(tmp_path):
    csv_file = tmp_path / "test_class_map_invalid.csv"
    # This will fail when trying to parse `int("invalid")`
    csv_file.write_text("index,mid,display_name\ninvalid,data,here\n")

    class_names = load_class_names(str(csv_file))
    assert class_names == {}

def test_load_class_names_exception_handling():
    with unittest.mock.patch('builtins.open', side_effect=Exception("Mocked open failure")):
        class_names = load_class_names("any_file.csv")
        assert class_names == {}

def test_format_predictions_none():
    predictions = np.zeros(10)
    class_names = {0: "Dog", 1: "Cat"}

    with unittest.mock.patch.object(listen2, 'CONFIDENCE_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_CLASSES', {}), \
         unittest.mock.patch.object(listen2, 'TOP_K', 2):

        result = format_predictions(predictions, class_names)
        assert result is None

def test_format_predictions_top_k():
    predictions = np.zeros(10)
    predictions[2] = 0.8
    predictions[4] = 0.6

    class_names = {2: "Dog", 4: "Cat"}

    with unittest.mock.patch.object(listen2, 'CONFIDENCE_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_THRESHOLD', 0.9), \
         unittest.mock.patch.object(listen2, 'TARGET_CLASSES', {}), \
         unittest.mock.patch.object(listen2, 'TOP_K', 2):

        result = format_predictions(predictions, class_names)
        assert result == "    Dog:  80.0% | Cat:  60.0%"

def test_format_predictions_target_classes():
    predictions = np.zeros(10)
    predictions[1] = 0.9
    predictions[2] = 0.8

    class_names = {1: "Scream", 2: "Dog"}

    with unittest.mock.patch.object(listen2, 'CONFIDENCE_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_THRESHOLD', 0.85), \
         unittest.mock.patch.object(listen2, 'TARGET_CLASSES', {1: "🚨 SCREAM"}), \
         unittest.mock.patch.object(listen2, 'TOP_K', 2):

        result = format_predictions(predictions, class_names)
        assert ">>> 🚨 SCREAM:  90.0%" in result
        assert "Dog:  80.0%" in result

def test_format_predictions_truncation():
    predictions = np.zeros(10)
    predictions[3] = 0.9

    class_names = {3: "This is a very long class name that should be truncated"}

    with unittest.mock.patch.object(listen2, 'CONFIDENCE_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_THRESHOLD', 0.99), \
         unittest.mock.patch.object(listen2, 'TARGET_CLASSES', {}), \
         unittest.mock.patch.object(listen2, 'TOP_K', 2):

        result = format_predictions(predictions, class_names)
        assert result == "    This is a very long cl...:  90.0%"

def test_format_predictions_missing_name():
    predictions = np.zeros(10)
    predictions[5] = 0.7

    class_names = {0: "Dog"} # 5 is missing

    with unittest.mock.patch.object(listen2, 'CONFIDENCE_THRESHOLD', 0.5), \
         unittest.mock.patch.object(listen2, 'TARGET_THRESHOLD', 0.99), \
         unittest.mock.patch.object(listen2, 'TARGET_CLASSES', {}), \
         unittest.mock.patch.object(listen2, 'TOP_K', 2):

        result = format_predictions(predictions, class_names)
        assert result == "    class_5:  70.0%"

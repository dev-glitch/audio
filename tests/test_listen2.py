import pytest
import unittest.mock
import sys

# Mock imports that may not be available in the testing environment
sys.modules['sounddevice'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime.interpreter'] = unittest.mock.MagicMock()
sys.modules['tensorflow.lite'] = unittest.mock.MagicMock()
sys.modules['tflite_runtime'] = unittest.mock.MagicMock()
sys.modules['tensorflow'] = unittest.mock.MagicMock()

from listen2 import load_class_names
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

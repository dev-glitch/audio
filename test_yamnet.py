import unittest
import tempfile
import os
import sys
import numpy as np
import tensorflow as tf
from unittest.mock import MagicMock

# Mock features since it's missing in this repo but yamnet.py imports it
sys.modules['features'] = MagicMock()

from yamnet import class_names

class TestClassNames(unittest.TestCase):
    def setUp(self):
        # Create a temporary CSV file representing a class map
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = os.path.join(self.temp_dir.name, "test_class_map.csv")
        with open(self.csv_path, "w") as f:
            f.write('index,mid,display_name\n')
            f.write('0,/m/09x0r,Speech\n')
            f.write('1,/m/05zppz,"Male speech, man speaking"\n')
            f.write('2,/m/02zsn,"Female speech, woman speaking"\n')

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_class_names_string_path(self):
        expected = np.array(["Speech", "Male speech, man speaking", "Female speech, woman speaking"])
        result = class_names(self.csv_path)
        np.testing.assert_array_equal(result, expected)

    def test_class_names_tensor_path(self):
        expected = np.array(["Speech", "Male speech, man speaking", "Female speech, woman speaking"])
        tensor_path = tf.constant(self.csv_path)
        result = class_names(tensor_path)
        np.testing.assert_array_equal(result, expected)

    def test_class_names_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            class_names("non_existent_file.csv")

if __name__ == '__main__':
    unittest.main()

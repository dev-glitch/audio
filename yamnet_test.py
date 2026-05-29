import sys
import unittest
from unittest.mock import MagicMock
import tempfile
import csv
import os
import numpy as np

# Mock features module before importing yamnet
sys.modules['features'] = MagicMock()

import tensorflow as tf
from tf_keras import layers, Model
import yamnet

class MockParams:
    patch_frames = 96
    patch_bands = 64
    batchnorm_center = True
    batchnorm_scale = False
    batchnorm_epsilon = 1e-4
    conv_padding = 'same'
    num_classes = 521
    classifier_activation = 'sigmoid'
    sample_rate = 16000
    stft_window_seconds = 0.025
    stft_hop_seconds = 0.010
    mel_bands = 64
    mel_min_hz = 125.0
    mel_max_hz = 7500.0
    log_offset = 0.001
    patch_window_seconds = 0.96
    patch_hop_seconds = 0.48


class TestYamnet(unittest.TestCase):
    def setUp(self):
        self.params = MockParams()
        tf.keras.backend.clear_session()

    def test_yamnet_model_builds(self):
        features_input = layers.Input(shape=(self.params.patch_frames, self.params.patch_bands))
        predictions, embeddings = yamnet.yamnet(features_input, self.params)

        self.assertEqual(predictions.shape[-1], self.params.num_classes)
        self.assertEqual(embeddings.shape[-1], 1024)  # based on last layer

        # Test input shape matches correctly
        self.assertEqual(predictions.shape[1:], (self.params.num_classes,))

    def test_yamnet_frames_model_builds(self):
        def mock_pad_waveform(waveform, params):
            return layers.Lambda(lambda x: x)(waveform)

        def mock_waveform_to_log_mel_spectrogram_patches(waveform_padded, params):
            spec = layers.Lambda(lambda x: tf.zeros((tf.shape(x)[0], 100, 64)))(waveform_padded)
            patches = layers.Lambda(lambda x: tf.zeros((tf.shape(x)[0], 96, 64)))(waveform_padded)
            return spec, patches

        yamnet.features_lib.pad_waveform = mock_pad_waveform
        yamnet.features_lib.waveform_to_log_mel_spectrogram_patches = mock_waveform_to_log_mel_spectrogram_patches

        model = yamnet.yamnet_frames_model(self.params)
        self.assertIsInstance(model, Model)
        self.assertEqual(len(model.outputs), 3)
        self.assertEqual(model.name, 'yamnet_frames')

    def test_class_names(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'mid', 'display_name'])
            writer.writerow(['0', '/m/09x0r', 'Speech'])
            writer.writerow(['1', '/m/05zppz', 'Male speech, man speaking'])
            filename = f.name

        try:
            names = yamnet.class_names(filename)
            self.assertEqual(len(names), 2)
            self.assertEqual(names[0], 'Speech')
            self.assertEqual(names[1], 'Male speech, man speaking')
            self.assertIsInstance(names, np.ndarray)
        finally:
            os.remove(filename)

    def test_class_names_with_tensor(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'mid', 'display_name'])
            writer.writerow(['0', '/m/09x0r', 'Speech'])
            writer.writerow(['1', '/m/05zppz', 'Male speech, man speaking'])
            filename = f.name

        try:
            tensor_filename = tf.constant(filename)
            names = yamnet.class_names(tensor_filename)
            self.assertEqual(len(names), 2)
            self.assertEqual(names[0], 'Speech')
            self.assertEqual(names[1], 'Male speech, man speaking')
            self.assertIsInstance(names, np.ndarray)
        finally:
            os.remove(filename)


    def test_batch_norm(self):
        input_layer = layers.Input(shape=(10, 10, 3))
        bn_func = yamnet._batch_norm('test_bn', self.params)
        output_layer = bn_func(input_layer)

        # Output shape should match input shape
        self.assertEqual(output_layer.shape, input_layer.shape)

        # Test the name was applied correctly
        # The layer might be named 'test_bn' or standard keras naming,
        # but let's check its properties.
        model = Model(inputs=input_layer, outputs=output_layer)
        self.assertEqual(model.layers[1].name, 'test_bn')
        self.assertTrue(model.layers[1].center)
        self.assertFalse(model.layers[1].scale)
        self.assertEqual(model.layers[1].epsilon, 1e-4)
if __name__ == '__main__':
    unittest.main()

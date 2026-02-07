#!/usr/bin/env python3
"""
Rebuilds YAMNet (spectrogram-input variant), loads local weights, and exports ONNX
with both class scores and embeddings outputs.
"""

import argparse
from pathlib import Path

import tensorflow as tf
import tf2onnx


def build_yamnet_spec_model(num_classes: int = 521) -> tf.keras.Model:
    layers = tf.keras.layers

    layer_defs = [
        ("conv", [3, 3], 2, 32),
        ("sep", [3, 3], 1, 64),
        ("sep", [3, 3], 2, 128),
        ("sep", [3, 3], 1, 128),
        ("sep", [3, 3], 2, 256),
        ("sep", [3, 3], 1, 256),
        ("sep", [3, 3], 2, 512),
        ("sep", [3, 3], 1, 512),
        ("sep", [3, 3], 1, 512),
        ("sep", [3, 3], 1, 512),
        ("sep", [3, 3], 1, 512),
        ("sep", [3, 3], 1, 512),
        ("sep", [3, 3], 2, 1024),
        ("sep", [3, 3], 1, 1024),
    ]

    def bn(name: str):
        return layers.BatchNormalization(
            name=name, center=True, scale=False, epsilon=1e-4
        )

    def conv_block(name, kernel, stride, filters, x):
        x = layers.Conv2D(
            name=f"{name}_conv",
            filters=filters,
            kernel_size=kernel,
            strides=stride,
            padding="same",
            use_bias=False,
            activation=None,
        )(x)
        x = bn(f"{name}_conv_bn")(x)
        x = layers.ReLU(name=f"{name}_relu")(x)
        return x

    def sep_block(name, kernel, stride, filters, x):
        x = layers.DepthwiseConv2D(
            name=f"{name}_depthwise_conv",
            kernel_size=kernel,
            strides=stride,
            depth_multiplier=1,
            padding="same",
            use_bias=False,
            activation=None,
        )(x)
        x = bn(f"{name}_depthwise_conv_bn")(x)
        x = layers.ReLU(name=f"{name}_depthwise_conv_relu")(x)
        x = layers.Conv2D(
            name=f"{name}_pointwise_conv",
            filters=filters,
            kernel_size=(1, 1),
            strides=1,
            padding="same",
            use_bias=False,
            activation=None,
        )(x)
        x = bn(f"{name}_pointwise_conv_bn")(x)
        x = layers.ReLU(name=f"{name}_pointwise_conv_relu")(x)
        return x

    inp = layers.Input(shape=(96, 64), dtype=tf.float32, name="serving_default_input_1")
    x = layers.Reshape((96, 64, 1), name="reshape_input")(inp)
    for i, (kind, kernel, stride, filters) in enumerate(layer_defs, start=1):
        if kind == "conv":
            x = conv_block(f"layer{i}", kernel, stride, filters, x)
        else:
            x = sep_block(f"layer{i}", kernel, stride, filters, x)

    embeddings = layers.GlobalAveragePooling2D(name="embeddings")(x)
    logits = layers.Dense(units=num_classes, use_bias=True, name="classifier")(embeddings)
    scores = layers.Activation("sigmoid", name="scores")(logits)

    return tf.keras.Model(inputs=inp, outputs=[scores, embeddings], name="yamnet_with_embeddings")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("../yamnet.h5"))
    p.add_argument("--output", type=Path, default=Path("../yamnet_with_embeddings.onnx"))
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def main():
    args = parse_args()

    model = build_yamnet_spec_model()
    model.load_weights(str(args.weights))

    spec = (tf.TensorSpec((None, 96, 64), tf.float32, name="serving_default_input_1"),)
    _model_proto, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=args.opset,
        output_path=str(args.output),
    )

    print(f"Exported: {args.output}")
    print("Outputs: scores (N, 521), embeddings (N, 1024)")


if __name__ == "__main__":
    main()

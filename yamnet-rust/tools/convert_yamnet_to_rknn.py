#!/usr/bin/env python3
"""
Convert YAMNet ONNX model to RKNN format for Orange Pi 5 Pro NPU.

Requirements:
  pip install rknn-toolkit2

Usage:
  python convert_yamnet_to_rknn.py --input yamnet.onnx --output yamnet.rknn
"""

import argparse
from pathlib import Path
from rknn.api import RKNN


def convert_onnx_to_rknn(onnx_path: str, rknn_path: str, quantize: bool = False):
    """Convert ONNX model to RKNN format for RK3588 NPU."""
    
    print(f"Converting {onnx_path} -> {rknn_path}")
    print(f"Quantization: {'enabled (int8)' if quantize else 'disabled (fp16)'}")
    
    # Create RKNN object
    rknn = RKNN(verbose=True)
    
    # Pre-process config
    print("--> Configuring RKNN...")
    ret = rknn.config(
        target_platform='rk3588',
        mean_values=[[0, 0, 0]],  # No normalization (done in Rust)
        std_values=[[1, 1, 1]],
        optimization_level=3,
        quantized_dtype='asymmetric_quantized-8' if quantize else 'float16',
        quantized_algorithm='normal',
        # Disable quantization for now to avoid accuracy loss
        # You can enable it later for better performance
    )
    
    if ret != 0:
        print('Config failed!')
        return False
    
    # Load ONNX model
    print(f"--> Loading ONNX model: {onnx_path}")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print('Load model failed!')
        return False
    
    # Build model
    print("--> Building RKNN model...")
    ret = rknn.build(do_quantization=quantize)
    if ret != 0:
        print('Build model failed!')
        return False
    
    # Export RKNN model
    print(f"--> Exporting to: {rknn_path}")
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print('Export failed!')
        return False
    
    # Optional: Test inference
    print("--> Testing inference...")
    ret = rknn.init_runtime()
    if ret != 0:
        print("Warning: Could not initialize runtime (normal on x86 host)")
    else:
        print("Runtime initialized successfully (running on ARM device?)")
    
    rknn.release()
    print(f"\n✅ Conversion successful: {rknn_path}")
    print(f"   Model size: {Path(rknn_path).stat().st_size / 1024 / 1024:.2f} MB")
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert YAMNet ONNX to RKNN")
    parser.add_argument("--input", required=True, help="Input ONNX model path")
    parser.add_argument("--output", required=True, help="Output RKNN model path")
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable int8 quantization (faster, slight accuracy loss)"
    )
    
    args = parser.parse_args()
    
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        return 1
    
    success = convert_onnx_to_rknn(args.input, args.output, args.quantize)
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())

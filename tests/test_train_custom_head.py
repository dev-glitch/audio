import sys
import os
import math
import numpy as np
import pytest

# Add yamnet-rust/tools to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'yamnet-rust', 'tools')))

from train_custom_head import hz_to_mel, mel_to_hz

def test_hz_to_mel_zero():
    assert hz_to_mel(0) == 0.0

def test_hz_to_mel_1000():
    # 2595 * log10(1 + 1000/700) = 2595 * log10(1 + 1.42857) = 2595 * log10(2.42857) ~ 999.98
    assert math.isclose(hz_to_mel(1000), 999.985, rel_tol=1e-4)

def test_hz_to_mel_array():
    hz_array = np.array([0, 1000, 2000])
    mel_array = hz_to_mel(hz_array)
    assert mel_array[0] == 0.0
    assert math.isclose(mel_array[1], 999.985, rel_tol=1e-4)
    assert mel_array[2] > mel_array[1]

def test_mel_to_hz_zero():
    assert mel_to_hz(0) == 0.0

def test_mel_to_hz_1000():
    # Should be close to 1000 since hz_to_mel(1000) ~ 1000
    assert math.isclose(mel_to_hz(1000), 1000.0, rel_tol=1e-2)

def test_roundtrip_hz_to_mel_to_hz():
    hz_values = [0, 100, 1000, 5000, 10000]
    for hz in hz_values:
        mel = hz_to_mel(hz)
        reconstructed_hz = mel_to_hz(mel)
        assert math.isclose(reconstructed_hz, hz, rel_tol=1e-5, abs_tol=1e-5)

def test_roundtrip_mel_to_hz_to_mel():
    mel_values = [0, 100, 1000, 2000, 3000]
    for mel in mel_values:
        hz = mel_to_hz(mel)
        reconstructed_mel = hz_to_mel(hz)
        assert math.isclose(reconstructed_mel, mel, rel_tol=1e-5, abs_tol=1e-5)

def test_hz_to_mel_negative():
    # -700 hz leads to log10(0) which is -inf
    # Below -700 leads to log10 of negative, which is nan
    with np.errstate(divide='ignore', invalid='ignore'):
        assert np.isneginf(hz_to_mel(-700))
        assert np.isnan(hz_to_mel(-800))

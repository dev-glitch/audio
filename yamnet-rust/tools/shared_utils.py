import numpy as np
from typing import List

# Audio parameters matching the scripts
SAMPLE_RATE = 16000
PATCH_SAMPLES = int(0.96 * SAMPLE_RATE)  # 15360
HOP_SAMPLES = int(0.48 * SAMPLE_RATE)  # 7680

def patchify(x: np.ndarray) -> List[np.ndarray]:
    """
    Split audio into fixed-length patches with a hop size.
    Pads if the audio is shorter than the patch size.
    """
    if len(x) < PATCH_SAMPLES:
        x = np.pad(x, (0, PATCH_SAMPLES - len(x)))
    patches = []
    for start in range(0, len(x) - PATCH_SAMPLES + 1, HOP_SAMPLES):
        patches.append(x[start : start + PATCH_SAMPLES])
    if not patches:
        patches.append(x[:PATCH_SAMPLES])
    return patches

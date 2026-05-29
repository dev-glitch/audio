import numpy as np
from typing import List

def patchify(x: np.ndarray, patch_samples: int, hop_samples: int) -> List[np.ndarray]:
    """
    Split a 1D audio array into overlapping patches.
    Pads the array with zeros if it's shorter than patch_samples.
    """
    if len(x) < patch_samples:
        x = np.pad(x, (0, patch_samples - len(x)))
    patches = []
    for start in range(0, len(x) - patch_samples + 1, hop_samples):
        patches.append(x[start : start + patch_samples])
    if not patches:
        patches.append(x[:patch_samples])
    return patches

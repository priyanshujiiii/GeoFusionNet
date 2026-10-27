"""Turn a (space x space x time) seismic neighborhood cube into one small
spatio-temporal patch per token (seismic time index), zero-padded at the
trace-time boundaries so every token gets a fixed-size patch.
"""
from __future__ import annotations

import numpy as np


def extract_seismic_patches(neighborhood: np.ndarray, time_indices: np.ndarray, patch_half_time: int) -> np.ndarray:
    """neighborhood: (S, S, N) traces. time_indices: (T,) seismic sample indices.
    Returns (T, S, S, 2*patch_half_time+1) float32 patches centered on each index.
    """
    padded = np.pad(neighborhood, ((0, 0), (0, 0), (patch_half_time, patch_half_time)), mode="constant")
    patch_len = 2 * patch_half_time + 1
    out = np.empty((len(time_indices),) + neighborhood.shape[:2] + (patch_len,), dtype=np.float32)
    for i, t in enumerate(time_indices):
        # t is an index into the *unpadded* axis; in padded coords the window starts at t
        out[i] = padded[:, :, t:t + patch_len]
    return out

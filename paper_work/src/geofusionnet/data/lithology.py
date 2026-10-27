"""No LAS file in this dataset has a discrete Litholog curve (see README).
This is the standard GR-cutoff sand/shale proxy used in its place: below the
cutoff is classified as sand/reservoir, at or above it as shale. It is a
derived heuristic, not a measured lithology.
"""
import numpy as np


def classify_sand_shale(gr: np.ndarray, cutoff_api: float = 75.0) -> np.ndarray:
    """Returns a bool array, True where GR < cutoff_api (sand/reservoir)."""
    return gr < cutoff_api

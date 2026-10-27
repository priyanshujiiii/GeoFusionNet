"""Block well-log curves onto the seismic's regular time grid so that, at
every seismic time sample within a well's logged interval, we have one
log-property vector token-aligned with one seismic time index -- this is
what lets the seismic and well-log Transformers attend over the same
sequence positions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .las_io import Well


@dataclass
class BlockedWell:
    name: str
    time_indices: np.ndarray               # (T,) seismic sample indices covered by this well
    values: dict[str, np.ndarray]          # curve -> (T,) block-averaged value (0.0 where absent)
    presence: dict[str, np.ndarray]        # curve -> (T,) bool, True if >=1 measured sample fell in that bin


def block_well(well: Well, twt_ms: np.ndarray, seismic_dt_ms: float, seismic_n_samples: int,
               curves: list[str]) -> BlockedWell:
    bin_idx = np.round(twt_ms / seismic_dt_ms).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, seismic_n_samples - 1)

    lo, hi = int(bin_idx.min()), int(bin_idx.max())
    n_bins_total = seismic_n_samples

    values = {}
    presence = {}
    for c in curves:
        v = well.curves[c]
        p = well.presence[c].astype(np.float64)
        sums = np.bincount(bin_idx, weights=v * p, minlength=n_bins_total)
        counts = np.bincount(bin_idx, weights=p, minlength=n_bins_total)
        mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        values[c] = mean[lo:hi + 1]
        presence[c] = (counts[lo:hi + 1] > 0)

    return BlockedWell(
        name=well.name,
        time_indices=np.arange(lo, hi + 1, dtype=np.int64),
        values=values,
        presence=presence,
    )


def block_categorical(twt_ms: np.ndarray, seismic_dt_ms: float, seismic_n_samples: int,
                       category_ids: np.ndarray, n_categories: int) -> np.ndarray:
    """Blocks a per-depth-sample categorical id (e.g. stratigraphic zone) onto
    the seismic time grid by majority vote per bin. Uses the identical
    bin_idx formula as block_well on the same twt_ms, so its output aligns
    1:1 with a BlockedWell built from the same twt_ms.
    """
    bin_idx = np.round(twt_ms / seismic_dt_ms).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, seismic_n_samples - 1)
    lo, hi = int(bin_idx.min()), int(bin_idx.max())

    counts = np.zeros((hi - lo + 1, n_categories), dtype=np.int64)
    np.add.at(counts, (bin_idx - lo, category_ids), 1)
    return counts.argmax(axis=1)

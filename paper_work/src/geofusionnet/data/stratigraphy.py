"""Stratigraphic zone conditioning from well tops/markers
(Well_data/All_wells_RawData/Tops/{well}_markers.txt: depth + formation top
name). Each depth sample is assigned the zone between the last marker crossed
going downward and the next one -- a categorical "which geological unit is
this sample in" feature, fused into the well-log Transformer as an embedding
alongside the curve values.
"""
from __future__ import annotations

import re

import numpy as np

ABOVE_FIRST_MARKER = "ABOVE_FIRST_MARKER"


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).upper()


def load_markers(path: str) -> tuple[np.ndarray, list[str]]:
    depths, names = [], []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                parts = line.split()
            if len(parts) < 2:
                continue
            depths.append(float(parts[0]))
            names.append(_normalize(" ".join(parts[1:])))
    depths_arr = np.asarray(depths, dtype=np.float64)
    order = np.argsort(depths_arr)
    return depths_arr[order], [names[i] for i in order]


def build_zone_vocab(all_marker_names: list[list[str]]) -> dict[str, int]:
    vocab = {ABOVE_FIRST_MARKER: 0}
    for names in all_marker_names:
        for name in names:
            if name not in vocab:
                vocab[name] = len(vocab)
    return vocab


def assign_zone_ids(depth: np.ndarray, marker_depths: np.ndarray, marker_names: list[str],
                     vocab: dict[str, int]) -> np.ndarray:
    """zone of a sample = name of the shallowest-crossed marker at or above it."""
    idx = np.searchsorted(marker_depths, depth, side="right") - 1
    above = vocab[ABOVE_FIRST_MARKER]
    zone_ids = np.full(len(depth), above, dtype=np.int64)
    valid = idx >= 0
    zone_ids[valid] = [vocab[marker_names[i]] for i in idx[valid]]
    return zone_ids

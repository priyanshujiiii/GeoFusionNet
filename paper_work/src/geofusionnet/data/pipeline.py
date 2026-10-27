"""Top-level raw data pipeline: LAS + SEG-Y -> per-well, time-aligned
(seismic patch, input log vector, target log vector) sequences. Run once;
the resulting WellSequence objects are then windowed/masked/normalized
per leave-one-well-out fold in dataset.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pathlib import Path

from .blocking import block_categorical, block_well
from .las_io import load_wells
from .patches import extract_seismic_patches
from .segy_io import SegyVolume
from .stratigraphy import assign_zone_ids, build_zone_vocab, load_markers
from .time_depth import build_time_depth, load_checkshot, load_velocity_grid

INPUT_CURVES = ["RHOB", "DT", "GR", "AI", "AI_REL", "PHIE"]
TARGET_CURVES = ["Vp", "RHOB", "AI"]          # multi-task prediction order: Vp, Density, P-Impedance
REQUIRED_FOR_TRIM = ["RHOB", "DT", "AI"]      # curves that must be measured for a depth sample to be usable


@dataclass
class WellSequence:
    name: str
    seismic_patches: np.ndarray    # (T, S, S, P) float32
    input_values: np.ndarray       # (T, C_in) float64, matches INPUT_CURVES order
    input_presence: np.ndarray     # (T, C_in) bool
    target_values: np.ndarray      # (T, C_out) float64, matches TARGET_CURVES order
    target_presence: np.ndarray    # (T, C_out) bool
    zone_ids: np.ndarray           # (T,) int64, stratigraphic zone id (see stratigraphy.py)
    time_indices: np.ndarray       # (T,) seismic sample index per token
    well_x: float
    well_y: float
    nearest_trace_dist_m: float


def build_well_sequences(config: dict) -> tuple[dict[str, WellSequence], int]:
    """Returns (sequences, n_zones) -- n_zones is the shared stratigraphic
    zone vocabulary size, fixed across all wells/folds, needed to size the
    zone embedding in the model.
    """
    paths = config["paths"]
    seismic_cfg = config["seismic"]
    td_cfg = config["time_depth"]

    seismic = SegyVolume(paths["segy_path"])
    vgrid = load_velocity_grid(paths["velocity_functions_path"])
    wells = load_wells(paths["las_dir"], paths["wells"])

    radius = seismic_cfg["spatial_radius"]
    patch_half_time = seismic_cfg["patch_half_time"]
    all_curves = list(dict.fromkeys(INPUT_CURVES + TARGET_CURVES))

    checkshot_dir = Path(paths["checkshot_dir"])
    tops_dir = Path(paths["tops_dir"])
    markers_by_well = {name: load_markers(str(tops_dir / f"{name}_markers.txt")) for name in wells}
    zone_vocab = build_zone_vocab([names for _, names in markers_by_well.values()])

    sequences: dict[str, WellSequence] = {}
    for name, well in wells.items():
        wt = well.trim_to_valid(REQUIRED_FOR_TRIM)

        checkshot_path = checkshot_dir / f"{name}_TD.txt"
        checkshot = load_checkshot(str(checkshot_path)) if checkshot_path.exists() else None
        if checkshot is None:
            print(f"[warn] well {name}: no checkshot file found at {checkshot_path}, "
                  f"falling back to the regional velocity grid")
        td = build_time_depth(wt, td_cfg["replacement_velocity"], checkshot=checkshot, velocity_grid=vgrid)

        bw = block_well(wt, td["twt_ms"], seismic.dt_ms, seismic.n_samples, curves=all_curves)

        marker_depths, marker_names = markers_by_well[name]
        raw_zone_ids = assign_zone_ids(wt.depth, marker_depths, marker_names, zone_vocab)
        # block_categorical computes bin_idx identically to block_well from the same
        # (depth, twt_ms), so its output is already aligned 1:1 with bw.time_indices
        zone_ids = block_categorical(td["twt_ms"], seismic.dt_ms, seismic.n_samples,
                                      raw_zone_ids, len(zone_vocab))
        assert len(zone_ids) == len(bw.time_indices)

        trace_idx, dist = seismic.nearest_trace(well.x, well.y)
        il, xl = seismic.trace_il_xl(trace_idx)
        neighborhood, valid = seismic.neighborhood_traces(il, xl, radius)
        if not valid.all():
            missing = int((~valid).sum())
            print(f"[warn] well {name}: {missing} traces missing in "
                  f"{2 * radius + 1}x{2 * radius + 1} neighborhood (survey edge), zero-filled")

        patches = extract_seismic_patches(neighborhood, bw.time_indices, patch_half_time)

        input_values = np.stack([bw.values[c] for c in INPUT_CURVES], axis=1)
        input_presence = np.stack([bw.presence[c] for c in INPUT_CURVES], axis=1)
        target_values = np.stack([bw.values[c] for c in TARGET_CURVES], axis=1)
        target_presence = np.stack([bw.presence[c] for c in TARGET_CURVES], axis=1)

        sequences[name] = WellSequence(
            name=name,
            seismic_patches=patches,
            input_values=input_values,
            input_presence=input_presence,
            target_values=target_values,
            target_presence=target_presence,
            zone_ids=zone_ids,
            time_indices=bw.time_indices,
            well_x=well.x, well_y=well.y,
            nearest_trace_dist_m=dist,
        )

    seismic.close()
    return sequences, len(zone_vocab)

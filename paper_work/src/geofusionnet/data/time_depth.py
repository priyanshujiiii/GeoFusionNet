"""Depth <-> two-way-time conversion.

CORRECTION (see README): earlier versions of this pipeline assumed no
checkshot survey existed for these wells and calibrated the sonic-integration
curve against the generic regional Time-Depth grid (Velocity_functions.txt,
itself labelled "example velocities, not measured"). That was wrong -- real
per-well checkshot surveys exist at
Well_data/All_wells_RawData/Checkshot/{well}_TD.txt (depth in m, TWT in s)
and are what this module now calibrates against by default. The regional
grid is kept only as a fallback for a well with no checkshot file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .las_io import Well


@dataclass
class VelocityGrid:
    locations: np.ndarray   # (M, 2) unique CDP X, Y
    depth: list             # length-M list of sorted depth arrays (m)
    time: list              # length-M list of sorted TWT arrays (ms), paired with depth

    def nearest_control_points(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        d2 = (self.locations[:, 0] - x) ** 2 + (self.locations[:, 1] - y) ** 2
        idx = int(np.argmin(d2))
        return self.depth[idx], self.time[idx]


def load_velocity_grid(path: str) -> VelocityGrid:
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, engine="python")
    df = df.rename(columns={"CDP-X": "x", "CDP-Y": "y", "Time(ms)": "time", "Depth(m)": "depth"})
    locations = []
    depths = []
    times = []
    for (x, y), group in df.groupby(["x", "y"], sort=False):
        order = np.argsort(group["depth"].to_numpy())
        locations.append((x, y))
        depths.append(group["depth"].to_numpy(dtype=np.float64)[order])
        times.append(group["time"].to_numpy(dtype=np.float64)[order])
    return VelocityGrid(locations=np.asarray(locations, dtype=np.float64), depth=depths, time=times)


def load_checkshot(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Real per-well checkshot survey: two columns, depth (m) and two-way
    time (s). Returns (depth_m, twt_ms) sorted by depth -- the raw files are
    not always depth-sorted (e.g. F03-2's last two rows are reversed).
    """
    data = np.loadtxt(path)
    depth, twt_s = data[:, 0], data[:, 1]
    order = np.argsort(depth)
    return depth[order], twt_s[order] * 1000.0


def sonic_twt(depth: np.ndarray, dt_us_per_m: np.ndarray, replacement_velocity: float) -> np.ndarray:
    """Integrate sonic slowness into an uncalibrated two-way-time curve (ms),
    starting from a surface replacement-velocity estimate for the interval
    between the surface and the first logged sample.
    """
    twt = np.empty_like(depth, dtype=np.float64)
    twt[0] = 2.0 * depth[0] / replacement_velocity * 1000.0  # ms
    dz = np.diff(depth)
    # two-way incremental time (ms) = 2 * DT(us/m) * dz(m) / 1000
    d_twt = 2.0 * dt_us_per_m[1:] * dz / 1000.0
    twt[1:] = twt[0] + np.cumsum(d_twt)
    return twt


def calibrate_drift(depth: np.ndarray, twt_uncalibrated: np.ndarray,
                     control_depth: np.ndarray, control_time: np.ndarray) -> np.ndarray:
    """Correct the sonic-integration curve toward the regional-grid control
    points via a smooth drift term, analogous to checkshot-drift correction.
    """
    mask = (control_depth >= depth[0]) & (control_depth <= depth[-1])
    cd, ct = control_depth[mask], control_time[mask]
    if cd.size < 2:
        return twt_uncalibrated  # not enough anchors within range, fall back to raw sonic integration

    twt_at_anchors = np.interp(cd, depth, twt_uncalibrated)
    drift_at_anchors = ct - twt_at_anchors
    drift = np.interp(depth, cd, drift_at_anchors, left=drift_at_anchors[0], right=drift_at_anchors[-1])
    return twt_uncalibrated + drift


def build_time_depth(well: Well, replacement_velocity: float,
                      checkshot: tuple[np.ndarray, np.ndarray] | None = None,
                      velocity_grid: VelocityGrid | None = None) -> dict:
    """Calibrates against a real per-well checkshot when given one (preferred);
    falls back to the nearest regional-grid location only if no checkshot is
    available for this well.
    """
    twt_raw = sonic_twt(well.depth, well.curves["DT"], replacement_velocity)
    if checkshot is not None:
        control_depth, control_time = checkshot
    elif velocity_grid is not None:
        control_depth, control_time = velocity_grid.nearest_control_points(well.x, well.y)
    else:
        control_depth, control_time = np.array([]), np.array([])
    twt = calibrate_drift(well.depth, twt_raw, control_depth, control_time)
    # enforce monotonicity (sonic slowness is always > 0 so this should already hold;
    # guard against any residual noise from the drift term)
    twt = np.maximum.accumulate(twt)
    return {"depth": well.depth, "twt_ms": twt}

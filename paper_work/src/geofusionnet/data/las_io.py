"""LAS well-log loading.

The F3 Demo LAS files expose: DEPTH (m), RHOB (kg/m3, density), DT (us/m,
sonic slowness), GR (API, gamma ray), AI (m/s * kg/m3, P-impedance), AI_REL
(relative impedance), PHIE (fraction, porosity). There is no Vp/Vs/Density
"_BLI" curve or Litholog in these files -- Vp is derived here from DT.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import lasio
import numpy as np


@dataclass
class Well:
    name: str
    x: float
    y: float
    depth: np.ndarray                  # (N,) metres, increasing
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    # True where the curve was actually measured at that depth sample; NaNs in
    # `curves` are replaced with 0.0 and their location recorded here instead,
    # so downstream code never has to special-case NaN.
    presence: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def step(self) -> float:
        return float(np.median(np.diff(self.depth)))

    def trim_to_valid(self, required_curves: list[str]) -> "Well":
        """Trim to the depth range where all `required_curves` were actually
        measured (F3 Demo logs have leading/trailing gaps, e.g. density/sonic
        tools not run from surface, but no gaps mid-well) -- so downstream
        code never has to supervise against a missing label.
        """
        mask = np.ones_like(self.depth, dtype=bool)
        for c in required_curves:
            mask &= self.presence[c]
        valid_idx = np.where(mask)[0]
        if valid_idx.size == 0:
            raise ValueError(f"Well {self.name}: no depth range with all of {required_curves} present")
        lo, hi = valid_idx[0], valid_idx[-1] + 1
        return Well(
            name=self.name, x=self.x, y=self.y,
            depth=self.depth[lo:hi],
            curves={k: v[lo:hi] for k, v in self.curves.items()},
            presence={k: v[lo:hi] for k, v in self.presence.items()},
        )


def _parse_location(las: lasio.LASFile) -> tuple[float, float]:
    loc = las.well["LOC"].value if "LOC" in las.well else ""
    # format: "X = 606554.0000 Y = 6080126.0000"
    x = y = None
    parts = loc.split()
    for i, tok in enumerate(parts):
        if tok == "X" and i + 2 < len(parts):
            x = float(parts[i + 2])
        if tok == "Y" and i + 2 < len(parts):
            y = float(parts[i + 2])
    if x is None or y is None:
        raise ValueError(f"Could not parse well location from LOC='{loc}'")
    return x, y


def load_well(path: str, name: str | None = None) -> Well:
    las = lasio.read(path)
    x, y = _parse_location(las)
    depth = np.asarray(las.index, dtype=np.float64)

    df = las.df()
    curves = {}
    presence = {}
    for mnemonic in ["RHOB", "DT", "GR", "AI", "AI_REL", "PHIE"]:
        if mnemonic not in df.columns:
            raise KeyError(f"Expected curve '{mnemonic}' not found in {path}, has {list(df.columns)}")
        raw = df[mnemonic].to_numpy(dtype=np.float64)
        present = ~np.isnan(raw)
        curves[mnemonic] = np.where(present, raw, 0.0)
        presence[mnemonic] = present

    # Vp (m/s) from sonic slowness DT (us/m): Vp = 1e6 / DT
    vp = np.where(presence["DT"], 1.0e6 / np.where(presence["DT"], curves["DT"], 1.0), 0.0)
    curves["Vp"] = vp
    presence["Vp"] = presence["DT"].copy()

    return Well(name=name or Path(path).stem, x=x, y=y, depth=depth, curves=curves, presence=presence)


def load_wells(las_dir: str, well_files: dict[str, str]) -> dict[str, Well]:
    wells = {}
    for well_name, filename in well_files.items():
        wells[well_name] = load_well(str(Path(las_dir) / filename), name=well_name)
    return wells

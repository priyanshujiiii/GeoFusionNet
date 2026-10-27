"""Minimal-footprint SEG-Y access: build an (inline, crossline) trace index
once from headers, then pull small trace neighborhoods on demand rather than
loading the full ~1.1 GB cube into memory.
"""
from __future__ import annotations

import numpy as np
import segyio


class SegyVolume:
    def __init__(self, path: str):
        self.path = path
        self._f = segyio.open(path, "r", ignore_geometry=True)
        self.n_traces = self._f.tracecount
        self.n_samples = len(self._f.samples)
        self.dt_ms = segyio.tools.dt(self._f) / 1000.0
        self._load_headers()

    def _load_headers(self) -> None:
        f = self._f
        self.inline = f.attributes(segyio.TraceField.INLINE_3D)[:].astype(np.int64)
        self.crossline = f.attributes(segyio.TraceField.CROSSLINE_3D)[:].astype(np.int64)
        raw_x = f.attributes(segyio.TraceField.CDP_X)[:].astype(np.float64)
        raw_y = f.attributes(segyio.TraceField.CDP_Y)[:].astype(np.float64)
        scalar = f.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(np.float64)

        # SEG-Y coordinate scalar convention: positive multiplies, negative divides
        # by its absolute value, 0 (or missing) means no scaling.
        scale = np.where(scalar > 0, scalar, np.where(scalar < 0, 1.0 / np.abs(scalar), 1.0))
        self.cdp_x = raw_x * scale
        self.cdp_y = raw_y * scale

        self.il_min, self.il_max = int(self.inline.min()), int(self.inline.max())
        self.xl_min, self.xl_max = int(self.crossline.min()), int(self.crossline.max())

        n_il = self.il_max - self.il_min + 1
        n_xl = self.xl_max - self.xl_min + 1
        self.index_grid = -np.ones((n_il, n_xl), dtype=np.int64)
        il_idx = self.inline - self.il_min
        xl_idx = self.crossline - self.xl_min
        self.index_grid[il_idx, xl_idx] = np.arange(self.n_traces)

    def nearest_trace(self, x: float, y: float) -> tuple[int, float]:
        """Nearest trace to an (x, y) point by CDP coordinate; returns (index, distance_m)."""
        d2 = (self.cdp_x - x) ** 2 + (self.cdp_y - y) ** 2
        idx = int(np.argmin(d2))
        return idx, float(np.sqrt(d2[idx]))

    def trace_il_xl(self, trace_idx: int) -> tuple[int, int]:
        return int(self.inline[trace_idx]), int(self.crossline[trace_idx])

    def trace(self, trace_idx: int) -> np.ndarray:
        return np.asarray(self._f.trace[int(trace_idx)])

    def neighborhood_traces(self, center_il: int, center_xl: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
        """Traces in a (2*radius+1) x (2*radius+1) inline/crossline window around a
        center location. Returns (traces, valid) where traces has shape
        (window, window, n_samples) and valid is a boolean (window, window) mask
        (missing bins in the survey outline are zero-filled and marked invalid).
        """
        size = 2 * radius + 1
        traces = np.zeros((size, size, self.n_samples), dtype=np.float32)
        valid = np.zeros((size, size), dtype=bool)

        for di in range(-radius, radius + 1):
            il = center_il + di
            gi = il - self.il_min
            if gi < 0 or gi >= self.index_grid.shape[0]:
                continue
            for dj in range(-radius, radius + 1):
                xl = center_xl + dj
                gj = xl - self.xl_min
                if gj < 0 or gj >= self.index_grid.shape[1]:
                    continue
                trace_idx = self.index_grid[gi, gj]
                if trace_idx < 0:
                    continue
                traces[di + radius, dj + radius] = self._f.trace[int(trace_idx)]
                valid[di + radius, dj + radius] = True
        return traces, valid

    def crossline_profile(self, il: int, xl_center: int, half_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A 1D swath of traces at fixed inline, crossline in
        [xl_center - half_width, xl_center + half_width]. Returns
        (traces (W, n_samples), valid (W,), crosslines (W,)) for a QC section plot.
        """
        gi = il - self.il_min
        crosslines = np.arange(xl_center - half_width, xl_center + half_width + 1)
        W = len(crosslines)
        traces = np.zeros((W, self.n_samples), dtype=np.float32)
        valid = np.zeros(W, dtype=bool)
        if gi < 0 or gi >= self.index_grid.shape[0]:
            return traces, valid, crosslines
        for k, xl in enumerate(crosslines):
            gj = xl - self.xl_min
            if gj < 0 or gj >= self.index_grid.shape[1]:
                continue
            trace_idx = self.index_grid[gi, gj]
            if trace_idx < 0:
                continue
            traces[k] = self._f.trace[int(trace_idx)]
            valid[k] = True
        return traces, valid, crosslines

    def time_axis_ms(self) -> np.ndarray:
        return np.arange(self.n_samples, dtype=np.float64) * self.dt_ms

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

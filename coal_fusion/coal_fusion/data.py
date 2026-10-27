"""Step 1 + 3: log conditioning, depth-to-time, seismic extraction at boreholes,
128-sample windowing and well-wise splits.

Every well ends up as a WellRecord on a uniform two-way-time grid:
logs (T, C_log), seismic (T, C_seis), targets (T, 5) with NaN wherever there is
no lab (core) measurement. Lab samples are placed at their nearest time sample,
never interpolated -- the loss masks everything else.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGETS = ["gcv", "ash", "moisture", "vm", "fc"]


@dataclass
class WellRecord:
    name: str
    twt: np.ndarray        # (T,) ms
    logs: np.ndarray       # (T, C_log)
    seismic: np.ndarray    # (T, C_seis)
    targets: np.ndarray    # (T, 5), NaN = no lab sample
    position: tuple        # (inline, xline) or (x, y)


# ---------------------------------------------------------------- step 1: logs

def despike(x: np.ndarray, window: int, nmad: float) -> np.ndarray:
    """Clip samples further than nmad * MAD from a rolling median."""
    from scipy.ndimage import median_filter
    out = x.copy()
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = np.isfinite(col)
        if ok.sum() < window:
            continue
        filled = np.interp(np.arange(len(col)), np.flatnonzero(ok), col[ok])
        med = median_filter(filled, size=window, mode="nearest")
        resid = filled - med
        mad = np.median(np.abs(resid)) * 1.4826 + 1e-12
        spikes = np.abs(resid) > nmad * mad
        out[spikes & ok, c] = med[spikes & ok]
    return out


def resample_depth(depth, values, step):
    grid = np.arange(depth.min(), depth.max() + 1e-9, step)
    out = np.full((len(grid), values.shape[1]), np.nan)
    for c in range(values.shape[1]):
        ok = np.isfinite(values[:, c])
        if ok.sum() > 1:
            out[:, c] = np.interp(grid, depth[ok], values[ok, c], left=np.nan, right=np.nan)
    return grid, out


def depth_to_twt(depth, checkshot):
    """checkshot: (N, 2) depth_m, twt_ms. Linear between shots, constant-velocity
    extrapolation beyond them using the end segments."""
    cd, ct = checkshot[:, 0], checkshot[:, 1]
    order = np.argsort(cd)
    cd, ct = cd[order], ct[order]
    t = np.interp(depth, cd, ct)
    v_top = (ct[1] - ct[0]) / max(cd[1] - cd[0], 1e-6)
    v_bot = (ct[-1] - ct[-2]) / max(cd[-1] - cd[-2], 1e-6)
    t = np.where(depth < cd[0], ct[0] + (depth - cd[0]) * v_top, t)
    t = np.where(depth > cd[-1], ct[-1] + (depth - cd[-1]) * v_bot, t)
    return t


def to_time_grid(twt, logs, targets, dt):
    grid = np.arange(np.ceil(twt.min()), np.floor(twt.max()) + 1e-9, dt)
    log_t = np.stack([np.interp(grid, twt, logs[:, c]) for c in range(logs.shape[1])], axis=1)
    tgt_t = np.full((len(grid), targets.shape[1]), np.nan)
    for c in range(targets.shape[1]):
        idx = np.flatnonzero(np.isfinite(targets[:, c]))
        if len(idx):
            k = np.clip(np.round((twt[idx] - grid[0]) / dt).astype(int), 0, len(grid) - 1)
            tgt_t[k, c] = targets[idx, c]
    return grid, log_t, tgt_t


def fill_derived_targets(df, cfg):
    if cfg["derive_gcv"] and "gcv" not in df:
        df["gcv"] = 85.6 * (100 - (1.1 * df["ash"] + df["moisture"])) - 60 * df["moisture"]
    if cfg["derive_fc"] and "fc" not in df and "vm" in df:
        df["fc"] = 100 - df["ash"] - df["moisture"] - df["vm"]
    for t in TARGETS:
        if t not in df:
            df[t] = np.nan
    return df


# ------------------------------------------------------------- seismic at well

class SeismicCubes:
    """Lazy trace lookup by (inline, xline) across one or more SEG-Y cubes."""

    def __init__(self, paths):
        import segyio
        self.files, self.index, self.t_axis = [], [], []
        for p in paths:
            f = segyio.open(p, "r", ignore_geometry=True)
            il = f.attributes(segyio.TraceField.INLINE_3D)[:]
            xl = f.attributes(segyio.TraceField.CROSSLINE_3D)[:]
            self.files.append(f)
            self.index.append({(int(a), int(b)): i for i, (a, b) in enumerate(zip(il, xl))})
            self.t_axis.append(np.asarray(f.samples, dtype=np.float64))

    def gather(self, il, xl, radius, twt_grid):
        chans = []
        for f, idx, t_ax in zip(self.files, self.index, self.t_axis):
            for di in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    k = idx.get((il + di, xl + dx), idx.get((il, xl)))
                    tr = np.asarray(f.trace[k], dtype=np.float64)
                    tr = (tr - tr.mean()) / (tr.std() + 1e-8)
                    chans.append(np.interp(twt_grid, t_ax, tr))
        return np.stack(chans, axis=1)


def load_real_wells(cfg):
    import pandas as pd
    d, pp = cfg["data"], cfg["preprocess"]
    heads = pd.read_csv(d["well_heads"]).set_index("name")
    cubes = SeismicCubes(d["segy_paths"])
    wells = []
    for path in sorted(Path(d["wells_dir"]).glob("*")):
        if path.suffix not in (".csv", ".xlsx"):
            continue
        name = path.stem
        df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
        df.columns = df.columns.str.lower()
        df = fill_derived_targets(df, d).sort_values(d["depth_col"])
        depth = df[d["depth_col"]].to_numpy(float)
        logs = despike(df[d["log_curves"]].to_numpy(float), pp["despike_window"], pp["despike_nmad"])
        zgrid, logs = resample_depth(depth, logs, pp["depth_step"])
        logs = np.where(np.isfinite(logs), logs, np.nanmedian(logs, axis=0))
        # lab samples: snap to the resampled depth grid, keep sparse
        tgt = np.full((len(zgrid), len(TARGETS)), np.nan)
        k = np.clip(np.round((depth - zgrid[0]) / pp["depth_step"]).astype(int), 0, len(zgrid) - 1)
        tgt[k] = df[TARGETS].to_numpy(float)
        cs_file = next(Path(d["checkshot_dir"]).glob(f"{name}.*"))
        checkshot = np.loadtxt(cs_file, delimiter="," if cs_file.suffix == ".csv" else None,
                               skiprows=1)[:, :2]
        twt = depth_to_twt(zgrid, checkshot)
        grid, log_t, tgt_t = to_time_grid(twt, logs, tgt, pp["dt_ms"])
        il, xl = int(heads.loc[name, "inline"]), int(heads.loc[name, "xline"])
        seis = cubes.gather(il, xl, pp["spatial_radius"], grid)
        wells.append(WellRecord(name, grid, log_t, seis, tgt_t, (il, xl)))
    return wells, cubes


# ----------------------------------------------------------- synthetic dataset

def make_synthetic(cfg, n_wells=8, n_t=900, n_il=120, n_xl=120, seed=0):
    """Laterally continuous coal-measure layering: seam ash content drives density,
    gamma and velocity; seismic is a Ricker-convolved impedance cube. Returns wells
    (with sparse lab samples) plus the full seismic cube for co-kriging."""
    from .welltie import ricker, reflectivity
    rng = np.random.default_rng(seed)
    dt = cfg["preprocess"]["dt_ms"]
    r = cfg["preprocess"]["spatial_radius"]
    yy, xx = np.meshgrid(np.arange(n_il), np.arange(n_xl), indexing="ij")
    n_layers = 30
    base = np.sort(rng.uniform(0, n_t * 0.9, n_layers))
    dip = rng.normal(0, 0.15, (n_layers, 2))
    ash_l = rng.uniform(10, 60, n_layers)
    coal = rng.random(n_layers) < 0.5
    ash_l[~coal] = rng.uniform(70, 90, (~coal).sum())          # shale/sandstone partings
    trend = rng.normal(0, 6, (n_layers, 2))
    tops = base[:, None, None] + dip[:, 0, None, None] * yy + dip[:, 1, None, None] * xx
    t = np.arange(n_t)[:, None, None]
    layer = (t[None] >= tops[:, None]).sum(0) - 1               # (T, IL, XL)
    layer = np.clip(layer, 0, n_layers - 1)
    ash = ash_l[layer] + trend[layer, 0] * yy / n_il + trend[layer, 1] * xx / n_xl
    ash = np.clip(ash + rng.normal(0, 1.5, ash.shape), 5, 95)
    moist = np.clip(12 - 0.09 * ash + rng.normal(0, 0.5, ash.shape), 1, 15)
    vm = np.clip(38 - 0.30 * ash + rng.normal(0, 1.0, ash.shape), 3, 45)
    fc = 100 - ash - moist - vm
    gcv = 85.6 * (100 - (1.1 * ash + moist)) - 60 * moist
    rho = 1.25 + 0.0135 * ash
    vp = 1900 + 22 * ash
    ai = rho * vp
    w = ricker(cfg["welltie"]["wavelet_freq"], dt)
    refl = reflectivity(ai, axis=0)
    cube = np.apply_along_axis(lambda s: np.convolve(s, w, mode="same"), 0, refl)
    cube += rng.normal(0, 0.15 * cube.std(), cube.shape)
    cube = (cube - cube.mean()) / cube.std()

    wells = []
    locs = rng.choice(np.arange(r + 5, n_il - r - 5), size=(n_wells, 2))
    grid = np.arange(n_t) * dt
    for i, (il, xl) in enumerate(locs):
        gr = 20 + 1.6 * ash[:, il, xl]
        res = 10 ** (3.0 - 0.025 * ash[:, il, xl])
        vs = vp[:, il, xl] / 1.9
        cal = 216 + rng.normal(0, 2, n_t)
        logs = np.stack([cal, rho[:, il, xl], gr, res, vp[:, il, xl], vs], axis=1)
        logs *= 1 + rng.normal(0, 0.02, logs.shape)
        spikes = rng.random(logs.shape) < 0.003
        logs[spikes] *= 3
        logs = despike(logs, cfg["preprocess"]["despike_window"], cfg["preprocess"]["despike_nmad"])
        tgt = np.stack([gcv, ash, moist, vm, fc], -1)[:, il, xl]
        lab = np.full_like(tgt, np.nan)
        keep = rng.random(n_t) < 0.15                            # sparse core samples
        lab[keep] = tgt[keep]
        seis = cube[:, il - r:il + r + 1, xl - r:xl + r + 1].reshape(n_t, -1)
        wells.append(WellRecord(f"W{i + 1:02d}", grid, logs, seis, lab, (int(il), int(xl))))
    truth = {"gcv": gcv, "ash": ash, "ai": ai}
    return wells, cube, truth


# --------------------------------------------------------------- step 3: windows

class Normalizer:
    def __init__(self, wells):
        logs = np.concatenate([w.logs for w in wells])
        tg = np.concatenate([w.targets for w in wells])
        self.log_mu, self.log_sd = logs.mean(0), logs.std(0) + 1e-8
        self.t_mu, self.t_sd = np.nanmean(tg, 0), np.nanstd(tg, 0) + 1e-8
        self.t_mu = np.nan_to_num(self.t_mu)
        self.t_sd = np.where(np.isfinite(self.t_sd), self.t_sd, 1.0)

    def logs(self, x):
        return (x - self.log_mu) / self.log_sd

    def targets(self, y):
        return (y - self.t_mu) / self.t_sd

    def inverse_targets(self, y):
        return y * self.t_sd + self.t_mu


def make_windows(wells, norm, length, stride):
    """Overlapping windows; the last window is snapped to the well's end so no
    lab sample is dropped."""
    out = {"logs": [], "seismic": [], "targets": [], "well": [], "start": []}
    for w in wells:
        T = len(w.twt)
        if T < length:
            continue
        starts = list(range(0, T - length + 1, stride))
        if starts[-1] != T - length:
            starts.append(T - length)
        L, S, Y = norm.logs(w.logs), w.seismic, norm.targets(w.targets)
        for s in starts:
            out["logs"].append(L[s:s + length])
            out["seismic"].append(S[s:s + length])
            out["targets"].append(Y[s:s + length])
            out["well"].append(w.name)
            out["start"].append(s)
    return {k: np.asarray(v) if k in ("well", "start") else np.asarray(v, dtype=np.float32)
            for k, v in out.items()}


def split_wells(wells, split_cfg, rng):
    names = [w.name for w in wells]
    if split_cfg["train"]:
        pick = lambda key: [w for w in wells if w.name in split_cfg[key]]
        return pick("train"), pick("val"), pick("test")
    order = rng.permutation(len(names))
    n_test = max(1, round(0.2 * len(names)))
    n_val = max(1, round(0.15 * len(names)))
    test = [wells[i] for i in order[:n_test]]
    val = [wells[i] for i in order[n_test:n_test + n_val]]
    train = [wells[i] for i in order[n_test + n_val:]]
    return train, val, test

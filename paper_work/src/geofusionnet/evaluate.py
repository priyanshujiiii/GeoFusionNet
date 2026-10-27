"""Well-tie QC: build a synthetic seismogram from the predicted P-Impedance
(from train.py's saved per-well predictions), compare it against the real
seismic trace at the well, and plot predicted-vs-actual logs alongside a
seismic section. This is the actual "seismic to well tie" deliverable, not
just curve-regression metrics.

Usage:
    python -m geofusionnet.evaluate --config configs/default.yaml --well F03-2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np

from .data.blocking import block_well
from .data.las_io import load_well
from .data.lithology import classify_sand_shale
from .data.pipeline import REQUIRED_FOR_TRIM
from .data.segy_io import SegyVolume
from .data.time_depth import build_time_depth, load_checkshot, load_velocity_grid
from .utils import ensure_dir, load_config

TARGET_NAMES = ["Vp", "Density", "P-Impedance"]


def ricker_wavelet(freq_hz: float, dt_ms: float, length_ms: float) -> np.ndarray:
    dt_s = dt_ms / 1000.0
    n = int(round(length_ms / dt_ms))
    n += 1 - (n % 2)  # force odd length so the wavelet is zero-phase / symmetric
    t = (np.arange(n) - n // 2) * dt_s
    a = (np.pi * freq_hz * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def dominant_frequency(trace: np.ndarray, dt_ms: float, min_hz: float = 5.0, max_hz: float = 60.0) -> float:
    """Amplitude-weighted spectral centroid within a plausible band for
    stacked marine seismic -- more robust than raw peak-picking, which tends
    to lock onto a single noisy high-frequency bin on short segments.
    """
    dt_s = dt_ms / 1000.0
    n = len(trace)
    spectrum = np.abs(np.fft.rfft(trace * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=dt_s)
    mask = (freqs > min_hz) & (freqs < max_hz)
    if not mask.any() or spectrum[mask].sum() <= 0:
        return 25.0
    return float(np.average(freqs[mask], weights=spectrum[mask]))


def reflectivity_from_impedance(impedance: np.ndarray) -> np.ndarray:
    r = (impedance[1:] - impedance[:-1]) / (impedance[1:] + impedance[:-1])
    return np.concatenate([[0.0], r])


def best_lagged_correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[float, int]:
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    best_corr, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        aa = a[-lag:] if lag < 0 else a[: len(a) - lag] if lag > 0 else a
        bb = b[: len(b) + lag] if lag < 0 else b[lag:] if lag > 0 else b
        n = min(len(aa), len(bb))
        if n < 5:
            continue
        corr = float(np.corrcoef(aa[:n], bb[:n])[0, 1])
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return best_corr, best_lag


def evaluate_well(config: dict, well_name: str) -> dict:
    out_dir = Path(config["paths"]["output_dir"])
    pred_path = out_dir / "predictions" / f"{well_name}.npz"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} not found -- run train.py first to produce predictions")
    data = np.load(pred_path)
    time_indices = data["time_indices"]
    preds_phys = data["preds_phys"]        # (T, 3) = Vp, Density, P-Impedance
    targets_phys = data["targets_phys"]
    target_present = data["target_present"]

    seismic = SegyVolume(config["paths"]["segy_path"])
    well_path = Path(config["paths"]["las_dir"]) / config["paths"]["wells"][well_name]
    well = load_well(str(well_path), well_name)
    trace_idx, dist_m = seismic.nearest_trace(well.x, well.y)
    il, xl = seismic.trace_il_xl(trace_idx)
    real_trace = seismic.trace(trace_idx)

    t_lo, t_hi = int(time_indices.min()), int(time_indices.max())
    real_segment = real_trace[t_lo:t_hi + 1]

    freq_hz = dominant_frequency(real_segment, seismic.dt_ms)
    wavelet = ricker_wavelet(freq_hz, seismic.dt_ms, length_ms=80.0)

    ai_pred = preds_phys[:, 2]
    reflectivity = reflectivity_from_impedance(ai_pred)
    synthetic = np.convolve(reflectivity, wavelet, mode="same")

    max_lag = max(1, int(round(40.0 / seismic.dt_ms)))
    corr, lag_samples = best_lagged_correlation(synthetic, real_segment, max_lag)
    lag_ms = lag_samples * seismic.dt_ms

    section, section_valid, crosslines = seismic.crossline_profile(il, xl, half_width=60)

    # GR-cutoff sand/shale proxy (no Litholog curve exists in these LAS files, see README)
    vgrid = load_velocity_grid(config["paths"]["velocity_functions_path"])
    wt = well.trim_to_valid(REQUIRED_FOR_TRIM)
    checkshot_path = Path(config["paths"]["checkshot_dir"]) / f"{well_name}_TD.txt"
    checkshot = load_checkshot(str(checkshot_path)) if checkshot_path.exists() else None
    td = build_time_depth(wt, config["time_depth"]["replacement_velocity"], checkshot=checkshot, velocity_grid=vgrid)
    bw_gr = block_well(wt, td["twt_ms"], seismic.dt_ms, seismic.n_samples, curves=["GR"])
    assert np.array_equal(bw_gr.time_indices, time_indices), \
        "GR block-averaging produced a different time grid than the saved predictions"
    is_sand = classify_sand_shale(bw_gr.values["GR"], config["lithology"]["gr_cutoff_api"])

    lithology_metrics = _metrics_by_lithology(preds_phys, targets_phys, target_present, is_sand)

    fig_dir = ensure_dir(str(out_dir / "figures"))
    common_kwargs = dict(
        well_name=well_name, freq_hz=freq_hz, corr=corr, lag_ms=lag_ms,
        section=section, crosslines=crosslines, well_xl=xl, dt_ms=seismic.dt_ms,
        t_lo=t_lo, t_hi=t_hi, synthetic=synthetic, real_segment=real_segment,
        time_indices=time_indices, preds_phys=preds_phys, targets_phys=targets_phys,
        target_present=target_present,
    )
    _plot_well_tie(fig_path=fig_dir / f"{well_name}_tie.png", is_sand=None, **common_kwargs)
    _plot_well_tie(fig_path=fig_dir / f"{well_name}_tie_lithology.png", is_sand=is_sand, **common_kwargs)
    seismic.close()

    result = {
        "well": well_name, "nearest_trace_dist_m": dist_m,
        "wavelet_freq_hz": freq_hz, "tie_correlation": corr, "tie_lag_ms": lag_ms,
        "sand_fraction": float(is_sand.mean()),
        "rmse_by_lithology": lithology_metrics,
    }
    with open(out_dir / f"{well_name}_tie_qc.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def _metrics_by_lithology(preds_phys: np.ndarray, targets_phys: np.ndarray, target_present: np.ndarray,
                           is_sand: np.ndarray) -> dict:
    out = {}
    for lith_name, lith_mask in [("sand", is_sand), ("shale", ~is_sand)]:
        out[lith_name] = {}
        for i, name in enumerate(TARGET_NAMES):
            m = lith_mask & target_present[:, i]
            if m.sum() < 2:
                out[lith_name][name] = None
                continue
            err = preds_phys[m, i] - targets_phys[m, i]
            out[lith_name][name] = {"rmse": float(np.sqrt(np.mean(err ** 2))), "n": int(m.sum())}
    return out


def _plot_well_tie(fig_path, well_name, freq_hz, corr, lag_ms, section, crosslines, well_xl, dt_ms,
                    t_lo, t_hi, synthetic, real_segment, time_indices, preds_phys, targets_phys,
                    target_present, is_sand=None):
    """is_sand=None reproduces the original 4-panel plot (no lithology track);
    pass the GR-cutoff sand/shale array to add a 5th lithology panel.
    """
    if is_sand is None:
        fig, axes = plt.subplots(1, 4, figsize=(16, 8), gridspec_kw={"width_ratios": [2, 1, 1, 1]})
    else:
        fig, axes = plt.subplots(1, 5, figsize=(17.5, 8), gridspec_kw={"width_ratios": [2, 1, 1, 1, 0.35]})
    time_ms_full = np.arange(section.shape[1]) * dt_ms
    well_col = np.argmin(np.abs(crosslines - well_xl))

    ax = axes[0]
    vmax = np.percentile(np.abs(section), 98) + 1e-9
    ax.imshow(section.T, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax,
              extent=[crosslines[0], crosslines[-1], time_ms_full[-1], time_ms_full[0]])
    seg_time = np.arange(t_lo, t_hi + 1) * dt_ms
    scale = 3.0 * (crosslines[-1] - crosslines[0]) / max(len(crosslines), 1)
    ax.plot(well_xl + real_segment / (np.abs(real_segment).max() + 1e-9) * scale, seg_time,
            color="black", lw=0.8, label="real trace")
    ax.plot(well_xl + synthetic / (np.abs(synthetic).max() + 1e-9) * scale, seg_time,
            color="red", lw=1.0, label="synthetic")
    ax.axvline(well_xl, color="cyan", ls="--", lw=0.8)
    ax.set_ylim(time_ms_full[-1], 0)
    ax.set_xlabel("crossline")
    ax.set_ylabel("TWT (ms)")
    ax.set_title(f"{well_name} tie: r={corr:.2f}, lag={lag_ms:.0f}ms, wavelet={freq_hz:.0f}Hz")
    ax.legend(loc="upper right", fontsize=8)

    time_ms = time_indices * dt_ms
    for i, ax in enumerate(axes[1:4]):
        present = target_present[:, i]
        ax.plot(preds_phys[:, i], time_ms, color="red", lw=1.0, label="predicted")
        ax.plot(np.where(present, targets_phys[:, i], np.nan), time_ms, color="black", lw=1.0, label="actual")
        ax.set_ylim(time_ms[-1], time_ms[0])
        ax.set_title(TARGET_NAMES[i])
        ax.set_xlabel(TARGET_NAMES[i])
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)

    if is_sand is not None:
        # lithology track: GR-cutoff sand/shale proxy (no measured Litholog curve exists)
        lith_ax = axes[4]
        lith_img = is_sand.astype(np.float32).reshape(-1, 1)
        cmap = matplotlib.colors.ListedColormap(["#8c8c8c", "#e8c96b"])  # shale=gray, sand=khaki
        lith_ax.imshow(lith_img, cmap=cmap, aspect="auto", vmin=0, vmax=1,
                       extent=[0, 1, time_ms[-1], time_ms[0]])
        lith_ax.set_ylim(time_ms[-1], time_ms[0])
        lith_ax.set_xticks([])
        lith_ax.set_title("Lithology*", fontsize=9)
        handles = [
            matplotlib.patches.Patch(color="#e8c96b", label="sand"),
            matplotlib.patches.Patch(color="#8c8c8c", label="shale"),
        ]
        lith_ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.03), fontsize=7, ncol=1)
        fig.suptitle("*Lithology is a GR-cutoff (<75 API) proxy -- no measured Litholog curve exists in this dataset",
                     fontsize=8, y=0.01)
        fig.tight_layout(rect=[0, 0.02, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def _print_comparison(results: dict[str, dict]) -> None:
    print("\n=== lithology-split RMSE comparison across wells (GR-cutoff sand/shale proxy) ===")
    header = f"{'well':10s} {'sand%':>6s}" + "".join(f" {n + '(sand)':>16s} {n + '(shale)':>16s}" for n in TARGET_NAMES)
    print(header)
    for well_name, r in results.items():
        row = f"{well_name:10s} {r['sand_fraction']:6.1%}"
        for name in TARGET_NAMES:
            for lith in ["sand", "shale"]:
                m = r["rmse_by_lithology"][lith][name]
                row += f" {m['rmse']:16.1f}" if m else f" {'n/a':>16s}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--well", default=None, help="omit to run all wells in the config and print a comparison")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.well:
        result = evaluate_well(config, args.well)
        print(json.dumps(result, indent=2))
    else:
        results = {}
        for well_name in config["paths"]["wells"]:
            print(f"evaluating {well_name} ...")
            results[well_name] = evaluate_well(config, well_name)
        _print_comparison(results)


if __name__ == "__main__":
    main()

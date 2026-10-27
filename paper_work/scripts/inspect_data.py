"""Sanity-check CLI: prints SEG-Y geometry and LAS curve/coverage summaries
without running any model code. Useful to re-verify the raw data assumptions
this pipeline depends on (curve names/units, survey geometry, well coverage).

Usage:
    python scripts/inspect_data.py --config configs/default.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from geofusionnet.data.las_io import load_wells  # noqa: E402
from geofusionnet.data.segy_io import SegyVolume  # noqa: E402
from geofusionnet.utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)

    print("=== SEG-Y ===")
    seismic = SegyVolume(config["paths"]["segy_path"])
    print(f"traces: {seismic.n_traces}, samples/trace: {seismic.n_samples}, dt: {seismic.dt_ms} ms")
    print(f"inline range: {seismic.il_min}-{seismic.il_max}, crossline range: {seismic.xl_min}-{seismic.xl_max}")
    print(f"total record length: {seismic.n_samples * seismic.dt_ms:.0f} ms")

    print("\n=== Wells ===")
    wells = load_wells(config["paths"]["las_dir"], config["paths"]["wells"])
    for name, well in wells.items():
        trace_idx, dist = seismic.nearest_trace(well.x, well.y)
        il, xl = seismic.trace_il_xl(trace_idx)
        print(f"\n{name}: x={well.x:.1f} y={well.y:.1f}  "
              f"depth {well.depth.min():.1f}-{well.depth.max():.1f}m (n={len(well.depth)}, step={well.step:.2f}m)")
        print(f"  nearest trace: il={il} xl={xl}, distance={dist:.1f} m")
        for curve, values in well.curves.items():
            presence = well.presence.get(curve)
            frac = presence.mean() if presence is not None else 1.0
            print(f"  {curve:10s} presence={frac:5.1%}  range=[{values[presence].min():.2f}, {values[presence].max():.2f}]"
                  if presence is not None and presence.any() else f"  {curve:10s} presence=0%")

    seismic.close()


if __name__ == "__main__":
    main()

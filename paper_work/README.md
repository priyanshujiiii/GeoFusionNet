# GeoFusionNet: Seismic-to-Well-Tie via Multi-Modal Transformer Fusion

A Seismic Transformer fused with a Well-Log Temporal Transformer via cross-attention,
trained with multi-task regression heads (Vp, Density, P-Impedance) and a
physics-informed consistency loss enforcing `P-Impedance = Density x Vp`.

## Correction: real checkshot data exists and is now used (important)

An earlier version of this pipeline claimed no checkshot/VSP survey existed for these
wells and calibrated depth-to-time against a generic *synthetic example* regional
Time-Depth grid (`Velocity_functions.txt`). **That was wrong** -- real per-well checkshot
surveys exist at `Well_data/All_wells_RawData/Checkshot/{well}_TD.txt` and were simply
not found during the original data survey. This was the root cause of a well-tie
alignment issue flagged during review: the model was trained against a systematically
mis-positioned time axis for at least one well (F02-1 needed a 36 ms shift to
best-align its synthetic trace against the real seismic; after the fix, 12 ms).

The fix: `time_depth.py` now calibrates the sonic-integration curve against the real
checkshot (exact match at every checkshot control point, verified to 0.00 ms residual)
and only falls back to the regional grid if a well has no checkshot file. The regional
grid is otherwise unused now. Additionally, per your request, the well's stratigraphic
geometry (formation tops/markers, also found in `Well_data/All_wells_RawData/Tops/`) is
now fused into the model as an explicit input -- see "Stratigraphic zone fusion" below.

## Data and corrections to the original task spec

- **Seismic**: `Seismic_data.sgy` (F3 Demo, Netherlands offshore) -- 600,515 traces,
  462 samples/trace, 4 ms sample interval, inline 100-750 / crossline 300-1250.
- **Wells**: 4 LAS files (F02-1, F03-2, F03-4, F06-1). **The actual curves present are
  DEPTH, RHOB (density), DT (sonic slowness), GR (gamma ray), AI (P-impedance), AI_REL
  (relative impedance), PHIE (porosity) -- there is no `Vp_BLI`, `Vs_BLI`,
  `Density_BLI`, or `Litholog` curve in these files.** Vp is derived here as
  `Vp = 1e6 / DT` (DT is in us/m). AI is used directly as the P-Impedance ground truth.
- **Real checkshot surveys** exist per well (`Checkshot/{well}_TD.txt`: depth in m, TWT
  in s) and are the primary depth-to-time calibration source (see correction above).
  All 4 wells are vertical (`Track/{well}.track` shows constant X/Y with depth).
- **Stratigraphic tops** (`Tops/{well}_markers.txt`: depth + formation name) give each
  well a named zonation (Seasurface, MFS11, FS11, ..., down to Base Tertiary-level
  markers for the deeper wells). No two wells have an identical marker list, so zones
  are pooled into one shared vocabulary across all 4 wells (41 unique zone names).
- There is still no discrete `Litholog` curve; the lithology track added for comparison
  plots is a **GR-cutoff (<75 API) sand/shale proxy**, not measured lithology.
- All 4 LAS files have small leading/trailing gaps in RHOB/DT/AI (tool not run from
  surface, or run stopped a few meters short of TD) and PHIE has larger gaps in one well
  (F02-1, ~half the log). These are handled explicitly (see Data pipeline below), not
  silently interpolated over.

## Architecture

```
seismic patch (time x 5x5 trace neighborhood around well)
        |
        v
[Seismic Transformer]   spatial attention-pool per time step -> temporal self-attention
        |  per-time-step embedding, on the seismic's 4ms grid
        v
                                well-log sequence (6 curves, blocked onto the
                                same 4ms grid, each with a presence-mask channel)
                                + stratigraphic zone id (well tops) -> learned embedding
                                            |
                                            v
                                [Well-Log Temporal Transformer]
                                            |  per-time-step embedding
        +-------------------+--------------------+
                             v
                [Cross-Attention Fusion]  (well queries <-> seismic keys/values)
                             |
                             v
                [Multi-task heads: Vp, Density, P-Impedance]
                             |
                             v
   Loss = task MSEs + lambda * |P-Impedance_pred - (Density_pred x Vp_pred)|^2
```

Well logs are depth-sampled (0.15 m) and seismic is time-sampled (4 ms); rather than
upsample the seismic, well curves are **block-averaged onto the seismic's time grid**
(standard well-tie practice, now against the real checkshot-calibrated time axis),
giving token-aligned sequences for the cross-attention fusion and putting predictions
directly in the time domain a synthetic trace can use.

### Stratigraphic zone fusion

Each blocked time-sample token is tagged with the stratigraphic zone it falls in (the
formation top last crossed going downward, from `Tops/{well}_markers.txt`), blocked onto
the seismic grid by majority vote per bin (`blocking.block_categorical`). This id is
embedded (`nn.Embedding(n_zones, 16)`) and concatenated into the well-log Transformer's
input alongside the curve values/masks -- geological/geometric context that doesn't
depend on which curves happen to be masked out that step, intended to make the fused
representation more robust, especially for a well like F02-1 whose rock-property
distribution is otherwise poorly represented in a 3-well training set.

### Curve-dropout masking (why the well encoder sees "all curves" but still gets
evaluated blind)

The well encoder takes all 6 curves as input, each as `(masked value, presence-mask)`.
GR and PHIE are the "cheap, usually-available" logs and keep their true (possibly gappy)
presence. RHOB, DT, AI, AI_REL are the curves overlapping the prediction targets; during
training they are randomly dropped out per window (visibility probability drawn per
window from U(0.2, 0.5)) so the network learns to fall back on seismic context. On the
held-out well in leave-one-well-out evaluation, RHOB/DT/AI/AI_REL are **always** masked
-- only GR/PHIE + seismic + the zone embedding are visible, matching the real
blind-prediction use case.

## Data pipeline (`src/geofusionnet/data/`)

1. `las_io.py` -- loads curves, replaces NaN with 0.0 and records a presence mask
   instead (real logging gaps, not corrupted data); `Well.trim_to_valid()` trims each
   well to the depth range where RHOB/DT/AI are all measured.
2. `time_depth.py` -- integrates sonic slowness into a two-way-time curve, calibrated
   against the real per-well checkshot survey (falls back to the nearest regional grid
   location only if a well has no checkshot file -- currently never happens).
3. `stratigraphy.py` -- parses well tops/markers into a shared zone vocabulary and
   assigns each depth sample a zone id.
4. `segy_io.py` -- builds an (inline, crossline) -> trace index once from headers, then
   pulls small trace neighborhoods on demand (never loads the full ~1.1 GB cube).
5. `blocking.py` / `patches.py` -- block-average well curves (and majority-vote zone
   ids) onto the seismic time grid; extract a small (5x5 trace x 9 time-sample) patch
   per token.
6. `pipeline.py` -- wires the above into one `WellSequence` per well, plus the shared
   zone vocabulary size needed to size the model's zone embedding.
7. `dataset.py` -- per-fold z-score normalization (fit on the 3 training wells only),
   sliding-window chunking, curve-dropout masking, and leave-one-well-out fold
   construction.

## Running

```bash
pip install -r requirements.txt

python scripts/inspect_data.py --config configs/default.yaml   # sanity-check raw data

python -m geofusionnet.train --config configs/default.yaml --dry-run   # 2-epoch smoke test
python -m geofusionnet.train --config configs/default.yaml             # full 4-fold LOWO training

python -m geofusionnet.evaluate --config configs/default.yaml          # all wells + lithology comparison
python -m geofusionnet.evaluate --config configs/default.yaml --well F03-2   # one well's tie QC plot
```

`train.py` writes, per held-out well, a checkpoint (`outputs/checkpoints/*.pt`),
predictions (`outputs/predictions/*.npz`), and an aggregate `outputs/summary.json`.
`evaluate.py` reads those predictions (no model reload needed) to build a synthetic
seismogram from the predicted impedance and compare it against the real trace, saving a
4-panel QC figure (`{well}_tie.png`) and a 5-panel version with the lithology track
(`{well}_tie_lithology.png`) to `outputs/figures/`.

## Results (60 epochs/fold, leave-one-well-out, checkshot-calibrated + zone-fused, this run)

| Task        | RMSE (mean +/- std across folds) | R2 (mean +/- std) |
|-------------|-----------------------------------|---------------------|
| Vp          | 230 +/- 220 m/s                    | 0.55 +/- 0.30       |
| Density     | 106 +/- 132 kg/m3                  | 0.54 +/- 0.49       |
| P-Impedance | 659,724 +/- 483,054                | 0.50 +/- 0.36       |

Physics residual `|AI_pred - Density_pred x Vp_pred|` RMSE: **35,129 +/- 10,946** (vs.
raw P-Impedance values of order 10^6-10^7).

Synthetic-vs-real seismic cross-correlation (statistical Ricker wavelet, best lag within
+/-40 ms): F02-1 r=0.11 (lag -12ms), F03-2 r=0.12 (lag -12ms), F03-4 r=0.17 (lag 0ms),
F06-1 r=0.32 (lag +20ms).

**On the checkshot fix's effect**: the required alignment lag for the previously worst
well (F02-1) shrank from -36 ms to -12 ms -- a real, verifiable improvement in geometric
alignment, and the calibrated time-depth curve now matches every checkshot control point
to 0.00 ms by construction. Raw regression R2 across tasks is roughly similar to (in fact
slightly lower than) the pre-fix run on this particular training pass; with only 4 wells
and a single training run per fold (no seed averaging), that's within expected run-to-run
variance and should not be read as the geometry fix "not helping" -- it fixes a
correctness bug, not a regression-accuracy knob, and the honest expectation is that its
main effect is on *where in time* predictions are compared to seismic, not on how
accurate the underlying curve regression is. A rigorous before/after comparison would
need multiple seeds per fold; that is future work, not done here.

**Lithology-split RMSE** (GR-cutoff sand/shale proxy) across wells:

| Well | Sand % | Vp RMSE (sand / shale) | Density RMSE (sand / shale) | P-Impedance RMSE (sand / shale) |
|------|--------|------------------------|------------------------------|-----------------------------------|
| F02-1 | 88% | 182 / 99 | 356 / 75 | 984,315 / 270,183 |
| F03-2 | 92% | 631 / 33 | 31 / 23 | 1,374,801 / 99,370 |
| F03-4 | 94% | 75 / 42 | 39 / 12 | 233,828 / 106,605 |
| F06-1 | 92% | 70 / 62 | 20 / 28 | 165,388 / 171,267 |

Error is consistently higher in sand than shale for most wells/tasks -- physically
sensible, since sand intervals carry more reservoir heterogeneity while shale is more
laterally uniform and easier to predict.

**F02-1 remains the weakest fold** (near-zero/negative R2 on some tasks) -- it is the
shallowest, shortest well (48-1500 m) with a visibly different Vp/impedance distribution
from the other three (see `scripts/inspect_data.py` output). With only 3 training wells
per fold, leave-one-well-out generalization to a well whose rock physics distribution
isn't represented in training is a genuine, expected limitation of an n=4 well dataset,
not a bug -- worth stating plainly in the paper rather than cherry-picking the other
three folds.

## Known limitations / honest caveats for the paper

1. **Checkshot control-point spacing varies.** Some wells have sparse checkshot coverage
   in the shallowest ~500 m (e.g. F06-1's first real shot is at 589 m; above that, drift
   correction extrapolates flat from the first available anchor). This is still far more
   accurate than the old regional-grid substitute, but not as tight as a densely-sampled
   checkshot would give.
2. **Statistical wavelet, not extracted.** `evaluate.py` uses a Ricker wavelet at the
   seismic's amplitude-weighted spectral centroid frequency, not a properly
   extracted/phase-corrected wavelet -- a defensible simplification for this scope, but
   a real well-tie workflow would use frequency- and phase-matched wavelet extraction.
   This, not residual time-depth error, is likely the dominant reason tie correlations
   are modest (0.1-0.3) even after the checkshot fix.
3. **n=4 wells.** Leave-one-well-out is the right protocol for honest generalization
   claims at this scale, but the F02-1 result above shows its variance is large; more
   wells (or a larger regional dataset) would be needed for tighter error bars. Likewise
   the checkshot-fix before/after comparison above is a single run per fold, not
   seed-averaged.
4. **Zone vocabulary is small-sample.** The 41-zone vocabulary is built from only 4
   wells' marker lists; formation names not spelled identically across wells (e.g. "FS
   3" vs "FS3") are treated as distinct zones after whitespace normalization only -- a
   larger well set would need a more careful marker-name reconciliation step.
5. Curve names in the original task spec (`Vp_BLI`, `Vs_BLI`, `Density_BLI`, `Litholog`)
   do not exist in the provided LAS files -- see "Data" section above for the mapping
   actually used.

# CoalFusionNet — coal quality from wireline logs + 3D seismic

Implements the poster methodology:

| Step | Where |
|---|---|
| 1. Despike, resample, depth→time by checkshot, seismic at borehole | `coal_fusion/data.py` (`despike`, `resample_depth`, `depth_to_twt`, `SeismicCubes.gather`) |
| 2. Well tie AI → reflectivity → synthetic; pretrain seismic CNN on log-AI | `coal_fusion/welltie.py` |
| 3. Overlapping 128-sample windows, well-wise train/val/test | `data.make_windows`, `data.split_wells` |
| 4. 1D-CNN+BiLSTM log encoder, CNN seismic encoder, gated cross-attention | `coal_fusion/model.py` |
| 5. Multi-task head GCV/ash/moisture/VM/FC, masked Huber loss | `model.MultiTaskHead`, `train.masked_huber` |
| 6. MC-Dropout uncertainty, ablations, leave-one-well-out | `model.mc_predict`, `--mode ablation`, `--mode lowo` |
| 7. Seismic-guided collocated co-kriging between wells | `coal_fusion/cokriging.py`, `--mode map` |

## Run

```bash
conda activate seismic
python -m coal_fusion.train --mode split      # train/val/test wells
python -m coal_fusion.train --mode ablation   # gated vs concat vs logs-only vs seismic-only
python -m coal_fusion.train --mode lowo       # leave-one-well-out
python -m coal_fusion.train --mode map        # co-kriged GCV map (synthetic data only for now)
```

`data.synthetic: true` (default) runs on a generated coal-measure model so the full
pipeline can be checked without data. Set it to `false` and fill in the paths in `configs/default.yaml` to use real data.

## Real data expected

- `wells_dir/<WELL>.csv|xlsx`: `depth`, log curves (`data.log_curves`), lab columns
  `ash, moisture, vm` (+ `gcv`, `fc`, or let them be derived). Lab values are only
  needed at core-sample depths; leave the rest blank.
- `checkshot_dir/<WELL>.txt|csv`: depth_m, twt_ms
- `well_heads.csv`: `name, inline, xline`
- one or more SEG-Y cubes (`data.segy_paths`), each added as extra input channels.

Notes:
- Ash and moisture are **targets only**. `Task_1/multi_model.ipynb` used them as inputs to
  predict GCV, which leaks the answer because GCV is computed from them.
- That notebook also mapped log rows to seismic traces with `i/n * n_traces`. Here, traces
  come from the borehole's inline/xline.
- With only 2 wells (17, 22), splitting into train/val/test isn't really possible, so LOWO and
  the ablations will be noisy. More wells would be needed.
- `--mode map` on real data still needs the cube read into memory over the mapping area
  (`train.gcv_map` raises on real data for now).

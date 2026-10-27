"""End-to-end driver.

  python -m coal_fusion.train --config configs/default.yaml --mode split     # train/val/test wells
  python -m coal_fusion.train --config configs/default.yaml --mode lowo      # leave-one-well-out
  python -m coal_fusion.train --config configs/default.yaml --mode ablation  # gated vs concat vs single-modality
  python -m coal_fusion.train --config configs/default.yaml --mode map       # co-kriged GCV map
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data as D
from .cokriging import collocated_cokrige
from .model import CoalFusionNet, mc_predict
from .welltie import ai_targets, pretrain_seismic_encoder, tie_quality


def masked_huber(pred, target, delta, weights):
    """Per-task Huber on lab-sampled positions only (target NaN elsewhere)."""
    mask = torch.isfinite(target)
    t = torch.where(mask, target, torch.zeros_like(target))
    l = torch.nn.functional.huber_loss(pred, t, delta=delta, reduction="none") * mask
    per_task = l.sum((0, 1)) / mask.sum((0, 1)).clamp(min=1)
    return (per_task * weights).sum(), per_task


def build_model(cfg, n_curves, n_seis, fusion=None):
    m = cfg["model"]
    return CoalFusionNet(n_curves, n_seis, len(D.TARGETS), m["d_model"], m["lstm_hidden"],
                         m["n_heads"], m["dropout"], fusion or m["fusion"])


def run_epoch(model, win, cfg, device, opt=None):
    tr = cfg["training"]
    weights = torch.tensor(cfg["loss"]["weights"], device=device)
    model.train(opt is not None)
    n = len(win["logs"])
    order = np.random.permutation(n) if opt else np.arange(n)
    tot, cnt = 0.0, 0
    for i in range(0, n, tr["batch_size"]):
        idx = order[i:i + tr["batch_size"]]
        x = torch.tensor(win["logs"][idx], device=device)
        s = torch.tensor(win["seismic"][idx], device=device)
        y = torch.tensor(win["targets"][idx], device=device)
        with torch.set_grad_enabled(opt is not None):
            loss, _ = masked_huber(model(x, s), y, cfg["loss"]["huber_delta"], weights)
        if opt:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += loss.item() * len(idx)
        cnt += len(idx)
    return tot / max(cnt, 1)


def fit(cfg, train_w, val_w, device, fusion=None, log=print):
    norm = D.Normalizer(train_w)
    L, st = cfg["windowing"]["length"], cfg["windowing"]["stride"]
    win_tr = D.make_windows(train_w, norm, L, st)
    win_va = D.make_windows(val_w, norm, L, st) if val_w else None
    model = build_model(cfg, win_tr["logs"].shape[-1], win_tr["seismic"].shape[-1], fusion).to(device)

    if model.fusion_mode != "logs_only" and cfg["welltie"]["pretrain_epochs"] > 0:
        ai = ai_targets(win_tr["logs"], norm, cfg["data"]["log_curves"])
        mse = pretrain_seismic_encoder(model.seis_enc, win_tr["seismic"], ai,
                                       cfg["welltie"]["pretrain_epochs"], device)
        log(f"    seismic CNN pretrained on log-AI: mse={mse:.3f}")

    tr = cfg["training"]
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tr["epochs"])
    best, best_state, wait = np.inf, None, 0
    for ep in range(tr["epochs"]):
        l_tr = run_epoch(model, win_tr, cfg, device, opt)
        l_va = run_epoch(model, win_va, cfg, device) if win_va else l_tr
        sched.step()
        if l_va < best:
            best, best_state, wait = l_va, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
        if ep % 10 == 0:
            log(f"    ep {ep:3d} train {l_tr:.4f} val {l_va:.4f}")
    model.load_state_dict(best_state)
    return model, norm


@torch.no_grad()
def predict_well(model, well, norm, cfg, device):
    """Stitch overlapping windows (average) into full-well mean/std in physical units."""
    L, st = cfg["windowing"]["length"], cfg["windowing"]["stride"]
    win = D.make_windows([well], norm, L, st)
    x = torch.tensor(win["logs"], device=device)
    s = torch.tensor(win["seismic"], device=device)
    mu, sd = mc_predict(model, x, s, cfg["training"]["mc_samples"])
    mu, sd = mu.cpu().numpy(), sd.cpu().numpy()
    T = len(well.twt)
    acc_mu, acc_sd, cnt = np.zeros((T, mu.shape[-1])), np.zeros((T, mu.shape[-1])), np.zeros((T, 1))
    for k, s0 in enumerate(win["start"]):
        acc_mu[s0:s0 + L] += mu[k]
        acc_sd[s0:s0 + L] += sd[k]
        cnt[s0:s0 + L] += 1
    cnt = np.maximum(cnt, 1)
    return norm.inverse_targets(acc_mu / cnt), (acc_sd / cnt) * norm.t_sd


def metrics(wells, preds):
    out = {}
    for j, t in enumerate(D.TARGETS):
        y = np.concatenate([w.targets[:, j] for w in wells])
        p = np.concatenate([pr[0][:, j] for pr in preds])
        s = np.concatenate([pr[1][:, j] for pr in preds])
        ok = np.isfinite(y)
        if ok.sum() < 2:
            continue
        y, p, s = y[ok], p[ok], s[ok]
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        r2 = float(1 - np.sum((y - p) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))
        cov = float(np.mean(np.abs(y - p) <= 1.96 * s))       # MC-Dropout 95% interval coverage
        out[t] = {"rmse": rmse, "mae": float(np.mean(np.abs(y - p))), "r2": r2,
                  "coverage95": cov, "mean_std": float(s.mean())}
    return out


def fmt(m):
    return "  ".join(f"{t}: R2={v['r2']:.3f} RMSE={v['rmse']:.2f} cov95={v['coverage95']:.2f}"
                     for t, v in m.items())


def load(cfg):
    if cfg["data"]["synthetic"]:
        wells, cube, _ = D.make_synthetic(cfg)
        return wells, cube
    wells, _ = D.load_real_wells(cfg)
    return wells, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["split", "lowo", "ablation", "map"], default="split")
    ap.add_argument("--epochs", type=int, help="override training.epochs")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    seed = cfg["training"]["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = cfg["training"]["device"] if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    wells, cube = load(cfg)
    print(f"{len(wells)} wells, {wells[0].logs.shape[1]} log curves, "
          f"{wells[0].seismic.shape[1]} seismic channels")
    print("Well tie QC:")
    for w in wells:
        print("   ", tie_quality(w, cfg["data"]["log_curves"], cfg["welltie"]["wavelet_freq"],
                                 cfg["preprocess"]["dt_ms"]))

    rng = np.random.default_rng(seed)
    results = {}
    if args.mode in ("split", "ablation"):
        train_w, val_w, test_w = D.split_wells(wells, cfg["windowing"]["split"], rng)
        print("train", [w.name for w in train_w], "val", [w.name for w in val_w],
              "test", [w.name for w in test_w])
        modes = ["gated", "concat", "logs_only", "seismic_only"] if args.mode == "ablation" \
            else [cfg["model"]["fusion"]]
        for fm in modes:
            print(f"[{fm}]")
            model, norm = fit(cfg, train_w, val_w, device, fusion=fm)
            m = metrics(test_w, [predict_well(model, w, norm, cfg, device) for w in test_w])
            print("   test:", fmt(m))
            results[fm] = m
            if fm == cfg["model"]["fusion"]:
                torch.save({"state": model.state_dict(), "cfg": cfg,
                            "norm": norm.__dict__}, out / "model.pt")

    elif args.mode == "lowo":
        per_fold = {}
        for i, held in enumerate(wells):
            rest = [w for j, w in enumerate(wells) if j != i]
            val_w, train_w = rest[:1], rest[1:]
            print(f"[fold {held.name}]")
            model, norm = fit(cfg, train_w, val_w, device)
            m = metrics([held], [predict_well(model, held, norm, cfg, device)])
            print("   ", fmt(m))
            per_fold[held.name] = m
        agg = {t: {k: (float(np.mean([f[t][k] for f in per_fold.values() if t in f])),
                       float(np.std([f[t][k] for f in per_fold.values() if t in f])))
                   for k in ("rmse", "r2", "coverage95")} for t in D.TARGETS}
        results = {"folds": per_fold, "mean_std": agg}
        for t, v in agg.items():
            print(f"  {t}: R2 {v['r2'][0]:.3f}±{v['r2'][1]:.3f}  RMSE {v['rmse'][0]:.2f}±{v['rmse'][1]:.2f}")

    elif args.mode == "map":
        results = gcv_map(cfg, wells, cube, device, out)

    json.dump(results, open(out / f"results_{args.mode}.json", "w"), indent=2)
    print("saved", out / f"results_{args.mode}.json")


def gcv_map(cfg, wells, cube, device, out, target="gcv"):
    """Interval-mean target map: fused-model predictions at wells (primary) co-kriged
    with a seismic-only model applied at every grid trace (secondary)."""
    if cube is None:
        raise NotImplementedError("map mode on real data: pass a loaded cube/grid "
                                  "(see README 'Co-kriging on real data')")
    j = D.TARGETS.index(target)
    fused, norm = fit(cfg, wells, [], device, fusion="gated")
    seis_only, norm_s = fit(cfg, wells, [], device, fusion="seismic_only")
    r = cfg["preprocess"]["spatial_radius"]
    n_t, n_il, n_xl = cube.shape
    t0, t1 = n_t // 4, 3 * n_t // 4                     # mapping interval (samples)

    well_xy = np.array([w.position for w in wells], float)
    well_z = np.array([predict_well(fused, w, norm, cfg, device)[0][t0:t1, j].mean() for w in wells])

    step = cfg["cokriging"]["grid_step"]
    il_g, xl_g = np.meshgrid(np.arange(r, n_il - r, step), np.arange(r, n_xl - r, step), indexing="ij")
    grid_xy = np.stack([il_g.ravel(), xl_g.ravel()], 1)
    dummy_logs = np.zeros_like(wells[0].logs)
    sec = []
    for il, xl in grid_xy:
        seis = cube[:, il - r:il + r + 1, xl - r:xl + r + 1].reshape(n_t, -1)
        wr = D.WellRecord("g", wells[0].twt, dummy_logs, seis, wells[0].targets, (il, xl))
        sec.append(predict_well(seis_only, wr, norm_s, cfg, device)[0][t0:t1, j].mean())
    sec = np.array(sec)
    sec_w = np.array([predict_well(seis_only, w, norm_s, cfg, device)[0][t0:t1, j].mean() for w in wells])
    ck = cfg["cokriging"]
    est, std, rho = collocated_cokrige(well_xy, well_z, grid_xy.astype(float), sec, sec_w,
                                       ck["range"], ck["nugget"])
    np.savez(out / f"{target}_map.npz", il=il_g, xl=xl_g, estimate=est.reshape(il_g.shape),
             std=std.reshape(il_g.shape), secondary=sec.reshape(il_g.shape), wells=well_xy)
    print(f"co-kriged {target} map: {il_g.shape}, primary/secondary corr at wells rho={rho:.2f}")
    return {"rho": rho, "map_mean": float(est.mean()), "map_std_mean": float(std.mean())}


if __name__ == "__main__":
    main()

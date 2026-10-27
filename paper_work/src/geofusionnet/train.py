"""Leave-one-well-out cross-validation training for GeoFusionNet.

Usage:
    python -m geofusionnet.train --config configs/default.yaml
    python -m geofusionnet.train --config configs/default.yaml --dry-run
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dataset import Normalizer, collate_fn, make_leave_one_out_folds
from .data.pipeline import TARGET_CURVES, WellSequence, build_well_sequences
from .losses import GeoFusionLoss
from .models.geofusionnet import GeoFusionNet
from .utils import ensure_dir, get_device, load_config, set_seed


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_one_fold(train_ds, test_ds, normalizer: Normalizer, config: dict, device: torch.device,
                    epochs: int, n_zones: int) -> tuple[torch.nn.Module, list[dict]]:
    model = GeoFusionNet(config, n_zones).to(device)
    loss_fn = GeoFusionLoss(normalizer, config["loss"]).to(device)
    t_cfg = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    loader = DataLoader(train_ds, batch_size=t_cfg["batch_size"], shuffle=True, collate_fn=collate_fn)

    history = []
    for epoch in range(epochs):
        model.train()
        epoch_metrics = []
        for batch in loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad()
            preds = model(batch)
            loss, metrics = loss_fn(preds, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            optimizer.step()
            epoch_metrics.append(metrics)
        avg = {k: float(np.mean([m[k] for m in epoch_metrics])) for k in epoch_metrics[0]}
        avg["epoch"] = epoch
        history.append(avg)
        print(f"  epoch {epoch + 1}/{epochs}  loss={avg['total']:.4f}  "
              f"vp={avg['vp_mse']:.4f} rho={avg['rho_mse']:.4f} ai={avg['ai_mse']:.4f} "
              f"physics={avg['physics_mse']:.4f}")
    return model, history


@torch.no_grad()
def reconstruct_well_predictions(model: torch.nn.Module, dataset, total_len: int, device: torch.device) -> dict:
    """Runs the model over every (non-overlapping) eval window and scatters
    predictions back into one contiguous per-well sequence, averaging any
    boundary overlap between adjacent windows.
    """
    model.eval()
    pred_sum = np.zeros((total_len, len(TARGET_CURVES)), dtype=np.float64)
    target_sum = np.zeros((total_len, len(TARGET_CURVES)), dtype=np.float64)
    target_mask_sum = np.zeros((total_len, len(TARGET_CURVES)), dtype=np.float64)
    count = np.zeros((total_len, 1), dtype=np.float64)

    for i, (name, start, length) in enumerate(dataset.windows):
        item = dataset[i]
        batch = collate_fn([item])
        batch = _to_device(batch, device)
        preds = model(batch)[0, :length].cpu().numpy()
        pred_sum[start:start + length] += preds
        target_sum[start:start + length] += item["targets"][:length].numpy()
        target_mask_sum[start:start + length] += item["target_mask"][:length].numpy()
        count[start:start + length] += 1.0

    preds_norm = pred_sum / np.clip(count, 1.0, None)
    # target value at a given token is identical across every window that covers it,
    # so averaging by window-overlap count reproduces the same value as averaging by
    # presence count; both give 0 where the token was never measured.
    targets_norm = target_sum / np.clip(count, 1.0, None)
    target_present = target_mask_sum > 0
    return {"preds_norm": preds_norm, "targets_norm": targets_norm, "target_present": target_present}


def unnormalize(x: np.ndarray, normalizer: Normalizer) -> np.ndarray:
    return x * normalizer.target_std + normalizer.target_mean


def compute_metrics(preds_phys: np.ndarray, targets_phys: np.ndarray, present: np.ndarray) -> dict:
    metrics = {}
    for i, name in enumerate(["Vp", "Density", "PImpedance"]):
        m = present[:, i]
        if m.sum() < 2:
            metrics[name] = {"rmse": None, "mae": None, "r2": None, "n": int(m.sum())}
            continue
        p, t = preds_phys[m, i], targets_phys[m, i]
        err = p - t
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
        metrics[name] = {"rmse": rmse, "mae": mae, "r2": r2, "n": int(m.sum())}
    return metrics


def compute_physics_residual(preds_phys: np.ndarray) -> float:
    vp, rho, ai = preds_phys[:, 0], preds_phys[:, 1], preds_phys[:, 2]
    residual = ai - rho * vp
    return float(np.sqrt(np.mean(residual ** 2)))


def run(config_path: str, dry_run: bool, only_wells: list[str] | None) -> None:
    config = load_config(config_path)
    set_seed(config["training"]["seed"])
    device = get_device(config["training"]["device"])
    print(f"device: {device}")

    print("building well sequences from SEG-Y + LAS ...")
    t0 = time.time()
    sequences: dict[str, WellSequence]
    sequences, n_zones = build_well_sequences(config)
    print(f"done in {time.time() - t0:.1f}s ({n_zones} stratigraphic zones): " +
          ", ".join(f"{n}(T={len(s.time_indices)})" for n, s in sequences.items()))

    out_dir = ensure_dir(config["paths"]["output_dir"])
    ckpt_dir = ensure_dir(str(out_dir / "checkpoints"))
    pred_dir = ensure_dir(str(out_dir / "predictions"))

    epochs = config["training"]["dry_run_epochs"] if dry_run else config["training"]["epochs"]
    fold_results = {}

    for held_out, train_ds, test_ds, normalizer in make_leave_one_out_folds(sequences, config):
        if only_wells and held_out not in only_wells:
            continue
        print(f"\n=== fold: held-out well = {held_out} "
              f"(train windows={len(train_ds)}, test windows={len(test_ds)}) ===")

        model, history = train_one_fold(train_ds, test_ds, normalizer, config, device, epochs, n_zones)

        total_len = len(sequences[held_out].time_indices)
        recon = reconstruct_well_predictions(model, test_ds, total_len, device)
        preds_phys = unnormalize(recon["preds_norm"], normalizer)
        targets_phys = unnormalize(recon["targets_norm"], normalizer)
        metrics = compute_metrics(preds_phys, targets_phys, recon["target_present"])
        physics_rmse = compute_physics_residual(preds_phys)
        print(f"  [{held_out}] metrics: {json.dumps(metrics, indent=2)}")
        print(f"  [{held_out}] physics |AI - RHOB*Vp| RMSE: {physics_rmse:.2f}")

        torch.save({
            "model_state": model.state_dict(),
            "config": config,
            "normalizer": normalizer.__dict__,
            "held_out_well": held_out,
        }, ckpt_dir / f"{held_out}.pt")

        np.savez(
            pred_dir / f"{held_out}.npz",
            time_indices=sequences[held_out].time_indices,
            preds_phys=preds_phys, targets_phys=targets_phys,
            target_present=recon["target_present"],
        )

        fold_results[held_out] = {"metrics": metrics, "physics_rmse": physics_rmse, "history": history}

    summary = {"folds": fold_results}
    for task in ["Vp", "Density", "PImpedance"]:
        for stat in ["rmse", "mae", "r2"]:
            vals = [fold_results[w]["metrics"][task][stat] for w in fold_results
                    if fold_results[w]["metrics"][task][stat] is not None]
            if vals:
                summary.setdefault("aggregate", {}).setdefault(task, {})[f"{stat}_mean"] = float(np.mean(vals))
                summary["aggregate"][task][f"{stat}_std"] = float(np.std(vals))
    phys_vals = [fold_results[w]["physics_rmse"] for w in fold_results]
    if phys_vals:
        summary.setdefault("aggregate", {})["physics_rmse_mean"] = float(np.mean(phys_vals))
        summary["aggregate"]["physics_rmse_std"] = float(np.std(phys_vals))

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsummary written to {out_dir / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wells", nargs="*", default=None, help="run only these held-out wells")
    args = parser.parse_args()
    run(args.config, args.dry_run, args.wells)


if __name__ == "__main__":
    main()

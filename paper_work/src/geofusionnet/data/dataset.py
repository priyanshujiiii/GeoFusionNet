"""Windowed, curve-masked, per-fold-normalized PyTorch Dataset built on top
of the raw WellSequence objects from pipeline.py, plus leave-one-well-out
fold construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .pipeline import INPUT_CURVES, WellSequence


@dataclass
class Normalizer:
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    seismic_mean: float
    seismic_std: float


def fit_normalizer(sequences: list[WellSequence], eps: float = 1e-6) -> Normalizer:
    all_input = np.concatenate([s.input_values for s in sequences], axis=0)
    all_input_pres = np.concatenate([s.input_presence for s in sequences], axis=0)
    all_target = np.concatenate([s.target_values for s in sequences], axis=0)
    all_target_pres = np.concatenate([s.target_presence for s in sequences], axis=0)

    n_in = all_input.shape[1]
    input_mean = np.zeros(n_in)
    input_std = np.ones(n_in)
    for c in range(n_in):
        vals = all_input[all_input_pres[:, c], c]
        if vals.size:
            input_mean[c] = vals.mean()
            input_std[c] = max(vals.std(), eps)

    n_out = all_target.shape[1]
    target_mean = np.zeros(n_out)
    target_std = np.ones(n_out)
    for c in range(n_out):
        vals = all_target[all_target_pres[:, c], c]
        if vals.size:
            target_mean[c] = vals.mean()
            target_std[c] = max(vals.std(), eps)

    seismic_concat = np.concatenate([s.seismic_patches.reshape(-1) for s in sequences])
    seismic_mean = float(seismic_concat.mean())
    seismic_std = max(float(seismic_concat.std()), eps)

    return Normalizer(input_mean, input_std, target_mean, target_std, seismic_mean, seismic_std)


class WellSeismicDataset(Dataset):
    """Each item is one (possibly padded) window of `chunk_length` consecutive
    time-aligned tokens from a single well: seismic patches, masked well-log
    input vectors, and multi-task regression targets.
    """

    def __init__(self, sequences: dict[str, WellSequence], normalizer: Normalizer, config: dict,
                 training: bool):
        self.sequences = sequences
        self.normalizer = normalizer
        self.training = training

        w_cfg = config["windowing"]
        self.chunk_length = w_cfg["chunk_length"]
        self.min_chunk_length = w_cfg["min_chunk_length"]
        stride = w_cfg["stride"] if training else self.chunk_length  # non-overlapping tiling at eval

        m_cfg = config["masking"]
        self.mask_prob_min = m_cfg["mask_prob_min"]
        self.mask_prob_max = m_cfg["mask_prob_max"]
        self._rng = np.random.default_rng(m_cfg["seed"] if training else m_cfg["seed"] + 1)

        c_cfg = config["curves"]
        self.maskable_idx = [INPUT_CURVES.index(c) for c in c_cfg["maskable"]]

        self.windows: list[tuple[str, int, int]] = []
        for name, seq in sequences.items():
            T = len(seq.time_indices)
            if T <= self.min_chunk_length:
                self.windows.append((name, 0, T))
                continue
            starts = list(range(0, max(T - self.chunk_length, 0) + 1, stride))
            if not starts or starts[-1] + self.chunk_length < T:
                starts.append(max(0, T - self.chunk_length))
            starts = sorted(set(starts))
            for s in starts:
                length = min(self.chunk_length, T - s)
                if length >= self.min_chunk_length or length == T:
                    self.windows.append((name, s, length))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict:
        name, start, length = self.windows[i]
        seq = self.sequences[name]
        sl = slice(start, start + length)

        seismic = seq.seismic_patches[sl]
        input_vals = seq.input_values[sl].copy()
        input_pres = seq.input_presence[sl].copy()
        target_vals = seq.target_values[sl]
        target_pres = seq.target_presence[sl]
        zone_ids = seq.zone_ids[sl]

        input_norm = (input_vals - self.normalizer.input_mean) / self.normalizer.input_std
        target_norm = (target_vals - self.normalizer.target_mean) / self.normalizer.target_std
        seismic_norm = (seismic - self.normalizer.seismic_mean) / self.normalizer.seismic_std

        visible = input_pres.copy()
        if self.training:
            for c_idx in self.maskable_idx:
                p = self._rng.uniform(self.mask_prob_min, self.mask_prob_max)
                drop = self._rng.random(length) < p
                visible[:, c_idx] = visible[:, c_idx] & (~drop)
        else:
            # blind-prediction evaluation: target-overlapping curves are never visible,
            # only the always-visible curves' true (possibly gappy) presence is kept
            for c_idx in self.maskable_idx:
                visible[:, c_idx] = False

        masked_input = input_norm * visible

        return {
            "well": name,
            "seismic": torch.from_numpy(seismic_norm).float(),
            "input_values": torch.from_numpy(masked_input).float(),
            "input_mask": torch.from_numpy(visible).float(),
            "targets": torch.from_numpy(target_norm).float(),
            "target_mask": torch.from_numpy(target_pres).float(),
            "zone_ids": torch.from_numpy(zone_ids).long(),
            "length": length,
        }


def collate_fn(batch: list[dict]) -> dict:
    max_len = max(item["length"] for item in batch)
    B = len(batch)
    S, Sp, P = batch[0]["seismic"].shape[1:]
    C_in = batch[0]["input_values"].shape[1]
    C_out = batch[0]["targets"].shape[1]

    seismic = torch.zeros(B, max_len, S, Sp, P)
    input_values = torch.zeros(B, max_len, C_in)
    input_mask = torch.zeros(B, max_len, C_in)
    targets = torch.zeros(B, max_len, C_out)
    target_mask = torch.zeros(B, max_len, C_out)
    zone_ids = torch.zeros(B, max_len, dtype=torch.long)
    seq_mask = torch.zeros(B, max_len)
    wells = []

    for b, item in enumerate(batch):
        L = item["length"]
        seismic[b, :L] = item["seismic"]
        input_values[b, :L] = item["input_values"]
        input_mask[b, :L] = item["input_mask"]
        targets[b, :L] = item["targets"]
        target_mask[b, :L] = item["target_mask"]
        zone_ids[b, :L] = item["zone_ids"]
        seq_mask[b, :L] = 1.0
        wells.append(item["well"])

    return {
        "seismic": seismic, "input_values": input_values, "input_mask": input_mask,
        "targets": targets, "target_mask": target_mask, "zone_ids": zone_ids,
        "seq_mask": seq_mask, "wells": wells,
    }


def make_leave_one_out_folds(sequences: dict[str, WellSequence], config: dict):
    """Yields (held_out_well_name, train_dataset, test_dataset, normalizer) for
    each of the len(sequences) leave-one-well-out folds.
    """
    names = list(sequences.keys())
    for held_out in names:
        train_seqs = {n: s for n, s in sequences.items() if n != held_out}
        test_seqs = {held_out: sequences[held_out]}
        normalizer = fit_normalizer(list(train_seqs.values()))
        train_ds = WellSeismicDataset(train_seqs, normalizer, config, training=True)
        test_ds = WellSeismicDataset(test_seqs, normalizer, config, training=False)
        yield held_out, train_ds, test_ds, normalizer

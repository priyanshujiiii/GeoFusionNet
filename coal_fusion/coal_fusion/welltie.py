"""Step 2: seismic-to-well tie (AI -> reflectivity -> synthetic) for data QC, and
pretraining of the seismic CNN to predict AI from the seismic gather."""
import numpy as np
import torch
import torch.nn as nn


def ricker(freq, dt_ms, length_ms=128):
    t = np.arange(-length_ms / 2, length_ms / 2 + dt_ms, dt_ms) / 1000.0
    a = (np.pi * freq * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def reflectivity(ai, axis=-1):
    ai = np.moveaxis(ai, axis, 0)
    r = np.zeros_like(ai)
    r[1:] = (ai[1:] - ai[:-1]) / (ai[1:] + ai[:-1] + 1e-12)
    return np.moveaxis(r, 0, axis)


def synthetic(ai, freq, dt_ms):
    return np.convolve(reflectivity(ai), ricker(freq, dt_ms), mode="same")


def tie_quality(well, log_curves, freq, dt_ms, max_lag=20):
    """Best normalized cross-correlation (and lag in samples) between the synthetic
    from log AI and the borehole-centre seismic trace."""
    rho = well.logs[:, log_curves.index("density")]
    vp = well.logs[:, log_curves.index("p_velocity")]
    syn = synthetic(rho * vp, freq, dt_ms)
    centre = well.seismic.shape[1] // 2 if well.seismic.shape[1] % 2 else 0
    real = well.seismic[:, centre]
    syn = (syn - syn.mean()) / (syn.std() + 1e-8)
    real = (real - real.mean()) / (real.std() + 1e-8)
    best = (-1.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        a, b = (syn[lag:], real[:len(real) - lag]) if lag >= 0 else (syn[:lag], real[-lag:])
        r = float(np.mean(a * b))
        if r > best[0]:
            best = (r, lag)
    return {"well": well.name, "r": best[0], "lag_samples": best[1]}


def ai_targets(windows_logs, norm, log_curves):
    """Normalized log-AI per window, from the (normalized) window logs."""
    i_rho, i_vp = log_curves.index("density"), log_curves.index("p_velocity")
    rho = windows_logs[..., i_rho] * norm.log_sd[i_rho] + norm.log_mu[i_rho]
    vp = windows_logs[..., i_vp] * norm.log_sd[i_vp] + norm.log_mu[i_vp]
    ai = rho * vp
    return ((ai - ai.mean()) / (ai.std() + 1e-8)).astype(np.float32)


def pretrain_seismic_encoder(encoder, seismic, ai, epochs, device, lr=1e-3, batch=32):
    """seismic: (N, L, C), ai: (N, L). Trains encoder + a throwaway linear head."""
    head = nn.Linear(encoder.out_dim, 1).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=lr)
    X, Y = torch.tensor(seismic), torch.tensor(ai)
    encoder.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            x, y = X[idx].to(device), Y[idx].to(device)
            loss = nn.functional.mse_loss(head(encoder(x)).squeeze(-1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
    return tot / len(X)

"""Step 7: collocated simple co-kriging (Markov model 1). Primary = network
prediction at the wells; secondary = seismic-only network prediction on every
grid node. Both are standardized, C12(h) = rho * C11(h)."""
import numpy as np


def exp_cov(h, rng, nugget):
    c = (1 - nugget) * np.exp(-3 * h / rng)
    return np.where(h == 0, 1.0, c)


def collocated_cokrige(well_xy, well_z, grid_xy, grid_sec, sec_at_wells, rng, nugget):
    """well_xy: (n,2), well_z: (n,), grid_xy: (m,2), grid_sec: (m,), sec_at_wells: (n,).
    Returns estimate and kriging std on the grid, in primary units."""
    zm, zs = well_z.mean(), well_z.std() + 1e-8
    sm, ss = grid_sec.mean(), grid_sec.std() + 1e-8
    z = (well_z - zm) / zs
    rho = float(np.corrcoef(well_z, sec_at_wells)[0, 1]) if len(well_z) > 2 else 0.0
    rho = np.clip(np.nan_to_num(rho), -0.95, 0.95)
    y = (grid_sec - sm) / ss
    n = len(z)
    C11 = exp_cov(np.linalg.norm(well_xy[:, None] - well_xy[None], axis=-1), rng, nugget)
    est, var = np.empty(len(grid_xy)), np.empty(len(grid_xy))
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = C11
    A[n, n] = 1.0
    for k, x0 in enumerate(grid_xy):
        c0 = exp_cov(np.linalg.norm(well_xy - x0, axis=1), rng, nugget)
        A[:n, n] = A[n, :n] = rho * c0
        b = np.append(c0, rho)
        w = np.linalg.solve(A + 1e-9 * np.eye(n + 1), b)
        est[k] = w[:n] @ z + w[n] * y[k]
        var[k] = max(1.0 - w @ b, 0.0)
    return est * zs + zm, np.sqrt(var) * zs, rho

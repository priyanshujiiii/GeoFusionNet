"""Multi-task regression heads: Vp, Density (RHOB), P-Impedance (AI), in that
order to match geofusionnet.data.pipeline.TARGET_CURVES. Sonic (DT) is not a
separate head -- it's reported downstream as 1e6 / Vp_pred.
"""
import torch
import torch.nn as nn


class MultiTaskHeads(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()

        def make_head() -> nn.Module:
            return nn.Sequential(
                nn.Linear(d_model, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        self.vp_head = make_head()
        self.rho_head = make_head()
        self.ai_head = make_head()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vp = self.vp_head(x).squeeze(-1)
        rho = self.rho_head(x).squeeze(-1)
        ai = self.ai_head(x).squeeze(-1)
        return torch.stack([vp, rho, ai], dim=-1)

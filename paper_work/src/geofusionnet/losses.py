"""Multi-task loss: per-task MSE (Vp, Density, P-Impedance) in normalized
space, plus a physics-informed consistency term enforcing
P-Impedance = Density x Vp on the (unnormalized) predictions. The
consistency term is evaluated on every valid sequence position regardless of
which targets were masked -- it is a self-consistency penalty on the
predictions themselves, not a supervised task.
"""
import torch
import torch.nn as nn

from .data.dataset import Normalizer


class GeoFusionLoss(nn.Module):
    def __init__(self, normalizer: Normalizer, loss_cfg: dict):
        super().__init__()
        self.register_buffer("target_mean", torch.tensor(normalizer.target_mean, dtype=torch.float32))
        self.register_buffer("target_std", torch.tensor(normalizer.target_std, dtype=torch.float32))
        self.w_vp = loss_cfg["w_vp"]
        self.w_rho = loss_cfg["w_rho"]
        self.w_ai = loss_cfg["w_ai"]
        self.lambda_physics = loss_cfg["lambda_physics"]

    def forward(self, preds: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
        # preds, batch["targets"]: (B, L, 3) = [Vp, RHOB, AI], normalized space
        mask = batch["target_mask"] * batch["seq_mask"].unsqueeze(-1)
        diff2 = (preds - batch["targets"]) ** 2
        denom = mask.sum(dim=(0, 1)).clamp(min=1.0)
        per_task = (diff2 * mask).sum(dim=(0, 1)) / denom
        task_loss = self.w_vp * per_task[0] + self.w_rho * per_task[1] + self.w_ai * per_task[2]

        vp = preds[..., 0] * self.target_std[0] + self.target_mean[0]
        rho = preds[..., 1] * self.target_std[1] + self.target_mean[1]
        ai = preds[..., 2] * self.target_std[2] + self.target_mean[2]
        residual = (ai - rho * vp) / self.target_std[2]  # rescale into normalized-AI units

        seq_mask = batch["seq_mask"]
        phys_loss = ((residual ** 2) * seq_mask).sum() / seq_mask.sum().clamp(min=1.0)

        total = task_loss + self.lambda_physics * phys_loss
        metrics = {
            "total": total.item(),
            "vp_mse": per_task[0].item(),
            "rho_mse": per_task[1].item(),
            "ai_mse": per_task[2].item(),
            "physics_mse": phys_loss.item(),
        }
        return total, metrics

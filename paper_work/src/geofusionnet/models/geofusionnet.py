"""Top-level GeoFusionNet: Seismic Transformer + Well-Log Temporal
Transformer (fused with a stratigraphic zone embedding) -> cross-attention
fusion -> multi-task heads (Vp, Density, P-Impedance), predicting in
per-fold-normalized space.
"""
import torch
import torch.nn as nn

from .fusion import FusionModule
from .heads import MultiTaskHeads
from .seismic_transformer import SeismicTransformer
from .welllog_transformer import WellLogTransformer


class GeoFusionNet(nn.Module):
    def __init__(self, config: dict, n_zones: int):
        super().__init__()
        m = config["model"]
        seismic_cfg = config["seismic"]
        n_in_curves = len(config["curves"]["input_curves"])
        patch_len = 2 * seismic_cfg["patch_half_time"] + 1
        spatial_size = 2 * seismic_cfg["spatial_radius"] + 1

        self.seismic_encoder = SeismicTransformer(
            patch_len, spatial_size, m["d_model"], m["n_heads"], m["ff_dim"], m["seismic_layers"], m["dropout"],
        )
        self.well_encoder = WellLogTransformer(
            n_in_curves, n_zones, m["zone_embed_dim"], m["d_model"], m["n_heads"], m["ff_dim"],
            m["well_layers"], m["dropout"],
        )
        self.fusion = FusionModule(m["d_model"], m["n_heads"], m["ff_dim"], m["fusion_layers"], m["dropout"])
        self.heads = MultiTaskHeads(m["d_model"], dropout=m["dropout"])

    def forward(self, batch: dict) -> torch.Tensor:
        seismic_emb = self.seismic_encoder(batch["seismic"], batch["seq_mask"])
        well_emb = self.well_encoder(batch["input_values"], batch["input_mask"], batch["zone_ids"],
                                      batch["seq_mask"])
        fused = self.fusion(well_emb, seismic_emb, batch["seq_mask"])
        return self.heads(fused)

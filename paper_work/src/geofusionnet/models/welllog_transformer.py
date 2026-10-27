"""Well-log branch: a Temporal Transformer over the blocked log sequence.
Each curve is fed as (masked value, presence-mask flag) so the network can
tell "measured but happens to be zero" apart from "not visible" -- covering
both real logging gaps and the deliberate curve-dropout used to make the
target curves (DT/RHOB/AI) sometimes withheld during training, always
withheld on the held-out well. A stratigraphic zone id (from well tops, see
data/stratigraphy.py) is fused in via a learned embedding -- geometry-derived
context that's independent of which curves happen to be masked out.
"""
import torch
import torch.nn as nn

from .positional import PositionalEncoding


class WellLogTransformer(nn.Module):
    def __init__(self, n_curves: int, n_zones: int, zone_embed_dim: int, d_model: int, n_heads: int,
                 ff_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.zone_embed = nn.Embedding(n_zones, zone_embed_dim)
        self.proj = nn.Linear(n_curves * 2 + zone_embed_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout,
                                            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers)

    def forward(self, values: torch.Tensor, mask: torch.Tensor, zone_ids: torch.Tensor,
                seq_mask: torch.Tensor) -> torch.Tensor:
        # values, mask: (B, L, C_in); zone_ids: (B, L) long; seq_mask: (B, L)
        zone_emb = self.zone_embed(zone_ids)
        x = torch.cat([values, mask, zone_emb], dim=-1)
        x = self.proj(x)
        x = self.pos_enc(x)
        key_padding_mask = seq_mask == 0
        return self.encoder(x, src_key_padding_mask=key_padding_mask)

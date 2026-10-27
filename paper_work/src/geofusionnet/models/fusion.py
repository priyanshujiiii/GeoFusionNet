"""Cross-attention fusion: well-log tokens (queries) attend over seismic
tokens (keys/values) at the same time-aligned sequence position and its
neighbors, then self-attend and refine -- the actual "well tie" step where
seismic context and log context get combined per depth/time sample.
"""
import torch
import torch.nn as nn


class FusionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, well_emb: torch.Tensor, seismic_emb: torch.Tensor,
                key_padding_mask: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(well_emb, seismic_emb, seismic_emb, key_padding_mask=key_padding_mask)
        x = self.norm1(well_emb + self.dropout(attn_out))
        self_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm2(x + self.dropout(self_out))
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x


class FusionModule(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([FusionBlock(d_model, n_heads, ff_dim, dropout) for _ in range(n_layers)])

    def forward(self, well_emb: torch.Tensor, seismic_emb: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = seq_mask == 0
        x = well_emb
        for block in self.blocks:
            x = block(x, seismic_emb, key_padding_mask)
        return x

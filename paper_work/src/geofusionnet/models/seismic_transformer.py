"""Seismic branch: a small spatial patch (time x neighboring traces) around
each token is pooled via attention into one embedding per time step, then a
Transformer encoder runs self-attention across the time-step sequence to
build waveform-context embeddings aligned with the well-log tokens.
"""
import torch
import torch.nn as nn

from .positional import PositionalEncoding


class SpatialPatchEmbedding(nn.Module):
    def __init__(self, patch_len: int, spatial_size: int, d_model: int, n_heads: int):
        super().__init__()
        self.proj = nn.Linear(patch_len, d_model)
        n_spatial = spatial_size * spatial_size
        self.spatial_pos = nn.Parameter(torch.randn(1, n_spatial, d_model) * 0.02)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, S, S, P)
        B, L, Sh, Sw, P = x.shape
        x = x.view(B * L, Sh * Sw, P)
        x = self.proj(x) + self.spatial_pos
        query = self.pool_query.expand(B * L, -1, -1)
        pooled, _ = self.pool_attn(query, x, x)
        pooled = self.norm(pooled.squeeze(1))
        return pooled.view(B, L, -1)


class SeismicTransformer(nn.Module):
    def __init__(self, patch_len: int, spatial_size: int, d_model: int, n_heads: int,
                 ff_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.embed = SpatialPatchEmbedding(patch_len, spatial_size, d_model, n_heads)
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout,
                                            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers)

    def forward(self, seismic: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        # seismic: (B, L, S, S, P), seq_mask: (B, L) with 1 = valid, 0 = pad
        x = self.embed(seismic)
        x = self.pos_enc(x)
        key_padding_mask = seq_mask == 0
        return self.encoder(x, src_key_padding_mask=key_padding_mask)

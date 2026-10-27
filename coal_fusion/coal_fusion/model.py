"""Steps 4-6: dual encoder (1D-CNN+BiLSTM logs, CNN seismic), gated cross-attention
fusion, multi-task head for GCV/ash/moisture/VM/FC, MC-Dropout inference."""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, k, dropout):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU(),
        nn.Dropout(dropout),
    )


class LogEncoder(nn.Module):
    """(B, L, C_log) -> (B, L, d). Local CNN features, then BiLSTM for sequence context."""

    def __init__(self, n_curves, d_model, lstm_hidden, dropout):
        super().__init__()
        self.cnn = nn.Sequential(conv_block(n_curves, d_model, 5, dropout),
                                 conv_block(d_model, d_model, 5, dropout))
        self.lstm = nn.LSTM(d_model, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * lstm_hidden, d_model)
        self.out_dim = d_model

    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.proj(h)


class SeismicEncoder(nn.Module):
    """(B, L, C_seis) -> (B, L, d). Neighbourhood traces x cubes are channels;
    dilated convs widen the temporal receptive field to roughly a wavelet length."""

    def __init__(self, n_channels, d_model, dropout):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(n_channels, d_model, 7, dropout),
            nn.Conv1d(d_model, d_model, 5, padding=4, dilation=2), nn.BatchNorm1d(d_model), nn.GELU(),
            nn.Conv1d(d_model, d_model, 5, padding=8, dilation=4), nn.BatchNorm1d(d_model), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = d_model

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class GatedCrossAttention(nn.Module):
    """Log tokens attend over seismic tokens; a learned sigmoid gate decides, per
    sample and channel, how much seismic context to admit."""

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Sigmoid())
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.last_gate = None

    def forward(self, h_log, h_seis):
        ctx, _ = self.attn(h_log, h_seis, h_seis)
        g = self.gate(torch.cat([h_log, ctx], dim=-1))
        self.last_gate = g.detach()
        x = self.norm1(h_log + g * ctx)
        return self.norm2(x + self.ff(x))


class MultiTaskHead(nn.Module):
    def __init__(self, d_model, n_tasks, dropout):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_tasks)])

    def forward(self, x):
        h = self.shared(x)
        return torch.cat([head(h) for head in self.heads], dim=-1)


class CoalFusionNet(nn.Module):
    """fusion: gated | concat | logs_only | seismic_only (the latter three are ablations)."""

    def __init__(self, n_curves, n_seis, n_tasks, d_model=64, lstm_hidden=32, n_heads=4,
                 dropout=0.2, fusion="gated"):
        super().__init__()
        self.fusion_mode = fusion
        self.log_enc = LogEncoder(n_curves, d_model, lstm_hidden, dropout)
        self.seis_enc = SeismicEncoder(n_seis, d_model, dropout)
        if fusion == "gated":
            self.fusion = GatedCrossAttention(d_model, n_heads, dropout)
        elif fusion == "concat":
            self.fusion = nn.Linear(2 * d_model, d_model)
        self.head = MultiTaskHead(d_model, n_tasks, dropout)

    def forward(self, logs, seismic):
        if self.fusion_mode == "logs_only":
            return self.head(self.log_enc(logs))
        if self.fusion_mode == "seismic_only":
            return self.head(self.seis_enc(seismic))
        h_log, h_seis = self.log_enc(logs), self.seis_enc(seismic)
        if self.fusion_mode == "concat":
            return self.head(self.fusion(torch.cat([h_log, h_seis], dim=-1)))
        return self.head(self.fusion(h_log, h_seis))


def enable_mc_dropout(model):
    """Eval mode (frozen BatchNorm stats) with Dropout layers kept stochastic."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def mc_predict(model, logs, seismic, n_samples):
    """Returns mean and std over n_samples stochastic forward passes."""
    enable_mc_dropout(model)
    draws = torch.stack([model(logs, seismic) for _ in range(n_samples)])
    model.eval()
    return draws.mean(0), draws.std(0)

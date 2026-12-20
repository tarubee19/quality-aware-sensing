"""Independent implementations of ResNet1D and DeepConvLSTM for window-level HR regression.

These follow the *descriptions* in the Multi-site PPG paper (Table 6): ResNet1D = stem conv + 8 residual blocks,
32 base filters, kernel 5; DeepConvLSTM = 4 conv layers (kernel 5, 64 filters) -> 2-layer LSTM(128) -> linear.
They are NOT copies of the (GPL-3.0) reference code and are labelled 'independent implementation' in all reports.
Input: (B, C, T) with T=200 (8 s at 25 Hz). Output: (B,) bpm (or (B, 2) mean/log-variance if heteroscedastic).
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, cin, cout, k=5, stride=1):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride, p); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, p); self.b2 = nn.BatchNorm1d(cout)
        self.act = nn.LeakyReLU(0.1)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv1d(cin, cout, 1, stride), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = self.act(self.b1(self.c1(x))); y = self.b2(self.c2(y))
        return self.act(y + (x if self.skip is None else self.skip(x)))


class ResNet1DEncoder(nn.Module):
    """Stem + 8 residual blocks; returns an embedding of size out_dim."""
    def __init__(self, in_ch=1, base=32, k=5, out_dim=None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, base, k, 1, k // 2), nn.BatchNorm1d(base), nn.LeakyReLU(0.1))
        cfg = [(base, base, 1), (base, base, 1), (base, 2 * base, 2), (2 * base, 2 * base, 1),
               (2 * base, 4 * base, 2), (4 * base, 4 * base, 1), (4 * base, 4 * base, 2), (4 * base, 4 * base, 1)]
        self.blocks = nn.Sequential(*[ResBlock(a, b, k, s) for a, b, s in cfg])
        self.out_dim = 4 * base
        self.proj = nn.Identity() if out_dim in (None, self.out_dim) else nn.Linear(self.out_dim, out_dim)
        if out_dim: self.out_dim = out_dim

    def forward(self, x):
        h = self.blocks(self.stem(x)).mean(-1)
        return self.proj(h)


class DeepConvLSTMEncoder(nn.Module):
    def __init__(self, in_ch=1, conv=64, k=5, lstm=128, dropout=0.5, bn=True):
        super().__init__()
        # bn=True adds BatchNorm after each conv. The paper's description lists no BN; without it our implementation sat on a
        # long loss plateau (predicting the mean) on noisy sites, so BN is a documented stabilising deviation (see docs/assumptions.md).
        layers, c = [], in_ch
        for _ in range(4):
            layers += [nn.Conv1d(c, conv, k)] + ([nn.BatchNorm1d(conv)] if bn else []) + [nn.ReLU()]; c = conv
        self.conv = nn.Sequential(*layers); self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(conv, lstm, num_layers=2, batch_first=True); self.out_dim = lstm

    def forward(self, x):
        h = self.drop(self.conv(x).transpose(1, 2))
        o, _ = self.lstm(h)
        return o[:, -1]


class HRRegressor(nn.Module):
    """Encoder + linear head. hetero=True outputs (mean, log_var)."""
    def __init__(self, backbone="resnet", in_ch=1, hetero=False):
        super().__init__()
        self.enc = ResNet1DEncoder(in_ch) if backbone == "resnet" else DeepConvLSTMEncoder(in_ch)
        self.hetero = hetero
        self.head = nn.Linear(self.enc.out_dim, 2 if hetero else 1)
        # centre output near typical HR so early training is stable (bias only; no data statistics from test)
        with torch.no_grad(): self.head.bias[0] = 80.0

    def forward(self, x):
        o = self.head(self.enc(x))
        return o if self.hetero else o[:, 0]

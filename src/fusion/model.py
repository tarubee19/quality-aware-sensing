"""Quality- and motion-aware adaptive multi-site fusion network.

Batch dict (all float tensors):
  x    (B,S,T)   per-site z-scored green PPG @25 Hz
  acc  (B,S,3,T) per-site mean-removed accelerometer @25 Hz
  q    (B,S)     external per-site quality probability (out-of-fold GBM on PPG features; inference-time only, no ECG)
  mp   (B,S)     log10 motion power
  mask (B,S)     1 = site available, 0 = missing (missing sites get -inf gate score => weight exactly 0)

Gate variants (cfg.gate):
  uniform   : fixed equal weights over available sites ('fixed fusion' ablation; weights not learned)
  emb       : g_i = MLP(e_i)                       (learned gate from sensor embeddings only)
  quality   : g_i = MLP([q_i])                      (quality only)
  emb+q     : g_i = MLP([e_i, q_i])                 (embedding + explicit quality)
  q+motion  : g_i = MLP([q_i, m_i])                 (quality + motion, no embedding)
  emb+q+motion : g_i = MLP([e_i, q_i, m_i])         (full proposed model)
  qdirect   : w_i = q_i / sum_j q_j                 (non-learned quality-weighted fusion)
Weights: w_i = exp(g_i)/sum_j exp(g_j) over available sites (masked softmax), saved for analysis.
Fusion (cfg.fuse): 'emb' -> head(sum_i w_i e_i)  |  'late' -> sum_i w_i * yhat_i
Uncertainty: head outputs log-variance; Gaussian NLL (see losses).
"""
import torch, torch.nn as nn, torch.nn.functional as F
from src.baselines.models import ResNet1DEncoder


class MotionEncoder(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(3, 16, 7, 2, 3), nn.ReLU(), nn.Conv1d(16, 32, 5, 2, 2), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(32 + 1, d)

    def forward(self, acc, mp):                       # acc (B,3,T), mp (B,)
        h = self.net(acc).squeeze(-1); return F.relu(self.fc(torch.cat([h, mp[:, None]], 1)))


class AdaptiveFusion(nn.Module):
    def __init__(self, n_sites=4, d=64, d_m=16, gate="emb+q+motion", fuse="emb", uncertainty="decoupled", aux_quality=True, shared_encoder=False):
        super().__init__()
        self.S, self.d, self.gate_mode, self.fuse_mode, self.unc = n_sites, d, gate, fuse, uncertainty
        mk = lambda: ResNet1DEncoder(1, 32, 5, out_dim=d)
        self.enc = nn.ModuleList([mk()] * 1 if shared_encoder else [mk() for _ in range(n_sites)]); self.shared = shared_encoder
        self.site_head = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_sites)])
        self.qhead = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_sites)]) if aux_quality else None   # learned quality logits
        self.use_motion = "motion" in gate
        self.menc = nn.ModuleList([MotionEncoder(d_m) for _ in range(n_sites)]) if self.use_motion else None
        gin = (d if gate.startswith("emb") else 0) + (1 if "q" in gate.replace("qdirect", "") and gate not in ("uniform", "emb") else 0) + (d_m if self.use_motion else 0)
        self.gate_in = gin
        self.gate = nn.ModuleList([nn.Sequential(nn.Linear(gin, 32), nn.ReLU(), nn.Linear(32, 1)) for _ in range(n_sites)]) if gin > 0 and gate not in ("uniform", "qdirect") else None
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.var_head = nn.Sequential(nn.Linear(d + 1, 32), nn.ReLU(), nn.Linear(32, 1)) if uncertainty != "none" else None
        with torch.no_grad(): self.head[-1].bias.fill_(80.0); [h.bias.fill_(80.0) for h in self.site_head]

    def forward(self, b):
        x, acc, q, mp, mask = b["x"], b["acc"], b["q"], b["mp"], b["mask"]
        B, S, T = x.shape
        E = torch.stack([self.enc[0 if self.shared else i](x[:, i:i + 1]) for i in range(S)], 1)          # (B,S,d)
        y_site = torch.cat([self.site_head[i](E[:, i]) for i in range(S)], 1)                               # (B,S)
        out = dict(y_site=y_site)
        if self.qhead is not None: out["q_logit"] = torch.cat([self.qhead[i](E[:, i]) for i in range(S)], 1)
        if self.gate_mode == "uniform": g = torch.zeros(B, S, device=x.device)
        elif self.gate_mode == "qdirect": g = torch.log(q.clamp_min(1e-3))
        else:
            feats = []
            for i in range(S):
                f = []
                if self.gate_mode.startswith("emb"): f.append(E[:, i])
                if self.gate_mode in ("quality", "emb+q", "q+motion", "emb+q+motion"): f.append(q[:, i:i + 1])
                if self.use_motion: f.append(self.menc[i](acc[:, i], mp[:, i]))
                feats.append(torch.cat(f, 1))
            g = torch.cat([self.gate[i](feats[i]) for i in range(S)], 1)
        g = g.masked_fill(mask <= 0, float("-inf")); w = torch.softmax(g, 1); out["w"] = w
        if self.fuse_mode == "emb":
            ef = (w.unsqueeze(-1) * E).sum(1); mu = self.head(ef).squeeze(-1)
        else:
            ef = (w.unsqueeze(-1) * E).sum(1); mu = (w * y_site).sum(1)
        out["mu"] = mu
        if self.var_head is not None:
            inp = torch.cat([ef.detach() if self.unc == "decoupled" else ef, mu.detach()[:, None] if self.unc == "decoupled" else mu[:, None]], 1)
            out["logvar"] = self.var_head(inp).squeeze(-1).clamp(-6, 8)
        return out


def fusion_loss(o, y, b, cfg):
    """Total loss = L1(mu) + a_site*mean_i L1(y_i) [available sites] + a_q*BCE(q_logit, qlabel) + a_unc*Gaussian NLL(mu, logvar).
    'decoupled' uncertainty: NLL gradient reaches only the variance head (mean is trained by L1 alone)."""
    mask = b["mask"]; L = F.l1_loss(o["mu"], y)
    site = ((o["y_site"] - y[:, None]).abs() * mask).sum() / mask.sum().clamp_min(1)
    L = L + cfg.get("a_site", 0.3) * site
    if "q_logit" in o and cfg.get("a_q", 0.2) > 0:
        L = L + cfg.get("a_q", 0.2) * (F.binary_cross_entropy_with_logits(o["q_logit"], b["qlab"], reduction="none") * mask).sum() / mask.sum().clamp_min(1)
    if "logvar" in o and cfg.get("a_unc", 0.1) > 0:
        mu = o["mu"].detach() if cfg.get("unc") == "decoupled" else o["mu"]
        nll = 0.5 * (o["logvar"] + (y - mu) ** 2 / torch.exp(o["logvar"])); L = L + cfg.get("a_unc", 0.1) * nll.mean()
    return L


def site_dropout_mask(B, S, p, device, generator=None):
    """Random site dropout (training only) keeping >=1 site per sample so the model learns to handle missing streams."""
    m = (torch.rand(B, S, device=device) > p).float()
    none = m.sum(1) == 0
    if none.any():
        idx = torch.randint(0, S, (int(none.sum()),), device=device); m[none, idx] = 1.0
    return m

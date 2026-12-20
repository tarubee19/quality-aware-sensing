"""Exploratory: behaviour of gate_emb vs proposed vs fixed_uniform when sites are masked at test time (checkpoints trained with 0.15 site-dropout).
Masking is a test-time intervention on trained models (NOT retraining per subset; not equivalent to a physically missing sensor). Seed-0 checkpoints only.
Saves per-window predictions to results/analysis/masked_predictions/ and participant-level paired differences to results/analysis/masked_paired.csv"""
import json, itertools, numpy as np, pandas as pd, torch
from pathlib import Path
from src.data.dataset import SITES, load_set
from src.fusion.model import AdaptiveFusion
from src.training.engine import get_device
from experiments.common import load_cfg
from experiments.run_fusion import predict_full

cfg = load_cfg("configs/fusion.yaml"); root = Path("results/fusion"); dev = get_device(); VAR = ["fixed_uniform", "gate_emb", "proposed"]
out = Path("results/analysis/masked_predictions"); out.mkdir(parents=True, exist_ok=True)
folds = json.load(open(root / "splits_and_config.json"))["folds"]; combos = [c for r in range(1, 5) for c in itertools.combinations(range(4), r)]
store = {(v, c): [] for v in VAR for c in combos}; ys, pids = [], []
for f in folds:
    d = load_set(cfg["_data"]["cache_root"], f["test"], cfg["test_stride"], keys=["green_z", "acc", "motion_power", "hr", "t0_ms"])
    for v in VAR:
        z = np.load(root / "predictions" / f"{v}_fold{f['fold']}_seed0.npz"); assert np.array_equal(z["t0_ms"], d["t0_ms"]) and np.array_equal(z["pid"], d["pid"])
        T = dict(x=torch.from_numpy(d["green_z"]), acc=torch.from_numpy(d["acc"]), q=torch.from_numpy(z["q_ext"]), mp=torch.from_numpy(np.log10(d["motion_power"] + 1e-6).astype(np.float32)), mask=torch.ones(len(d["hr"]), 4), qlab=torch.zeros(len(d["hr"]), 4))
        vc = cfg["variants"][v]; m = AdaptiveFusion(4, gate=vc["gate"], fuse=vc["fuse"], uncertainty=vc["uncertainty"]).to(dev); m.load_state_dict(torch.load(root / "runs" / f"{v}_fold{f['fold']}_seed0" / "best.pt", map_location=dev))
        for c in combos:
            mask = np.zeros((1, 4), np.float32); mask[0, list(c)] = 1; store[(v, c)].append(predict_full(m, T, dev, mask=mask)["mu"])
    ys.append((d["hr"], d["pid"]))
y = np.concatenate([a[0] for a in ys]); pid = np.concatenate([a[1] for a in ys]); P = np.unique(pid); rng = np.random.default_rng(0); pidx = {p: np.where(pid == p)[0] for p in P}
pred = {k: np.concatenate(v) for k, v in store.items()}; np.savez_compressed(out / "masked_preds.npz", y=y, pid=pid, **{f"{v}|{'+'.join(SITES[i] for i in c)}": p for (v, c), p in pred.items()})
pairs = [("gate_emb", "proposed"), ("gate_emb", "fixed_uniform"), ("proposed", "fixed_uniform")]; rows = []
for c in combos:
    nm = "+".join(SITES[i] for i in c)
    for a, b in pairs:
        ea, eb = np.abs(pred[(a, c)] - y), np.abs(pred[(b, c)] - y); d = np.array([(ea[pidx[p]] - eb[pidx[p]]).mean() for p in P]); boot = np.array([d[rng.integers(0, len(P), len(P))].mean() for _ in range(2000)])
        rows.append(dict(sites=nm, n_sites=len(c), A=a, B=b, mae_A=float(ea.mean()), mae_B=float(eb.mean()), mean_participant_diff_A_minus_B=d.mean(), ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), n_participants_A_better=int((d < 0).sum()), n_participants=len(P),
                         p90_A=float(np.percentile(ea, 90)), p90_B=float(np.percentile(eb, 90))))
pd.DataFrame(rows).to_csv("results/analysis/masked_paired.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))

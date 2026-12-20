"""Independent re-check of the final batch from saved predictions (needs the git-ignored prediction files).
PYTHONPATH=. python -m experiments.verify_final"""
import json, glob, hashlib, os, numpy as np, pandas as pd
from pathlib import Path
R = Path("results/final_experiments"); S = R/"summaries"
sp = json.load(open("results/baselines/splits_and_config.json"))
print("split keys", list(sp)[:6])
T = pd.read_csv(S/"model_summary.csv").set_index("model"); inv = pd.read_csv(S/"config_inventory.csv")
ref = None; bad = []; seedmae = {}
for mm, g in inv.groupby("model"):
    for s, h in g.groupby("seed"):
        assert sorted(h.fold) == [0,1,2,3,4] and h.prediction.nunique() == 5
        z = [np.load(f) for f in h.sort_values("fold").prediction]
        d = pd.concat([pd.DataFrame(dict(pid=a["pid"], t0=a["t0_ms"], y=a["y"].astype(float), p=a["pred"].astype(float), f=k)) for k, a in enumerate(z)], ignore_index=True)
        assert len(d) == 190033 and d.pid.nunique() == 20 and not d.duplicated(["pid","t0"]).any() and np.isfinite(d[["p","y"]].values).all()
        assert (d.groupby("pid").f.nunique() == 1).all()
        if ref is None: ref = d
        assert (d.pid.values == ref.pid.values).all() and (d.t0.values == ref.t0.values).all() and np.allclose(d.y, ref.y) and (d.f == ref.f).all()
        e = d.p - d.y; seedmae[(mm,s)] = (e.abs().mean(), np.sqrt((e**2).mean()), e.abs().groupby(d.pid).mean())
        if abs(e.abs().mean() - T.loc[mm, f"mae_seed{s}"]) > 1e-4: bad.append((mm,s))
for mm in T.index:
    rm = np.mean([seedmae[(mm,s)][1] for s in range(3)])
    assert abs(rm - T.loc[mm,"rmse"]) < 1e-3
print("runs verified", len(seedmae), "seed-MAE mismatches", bad)
pa = {m: sum(seedmae[(m,s)][2] for s in range(3))/3 for m in T.index}
rng = np.random.default_rng(123); idx = rng.integers(0, 20, (20000, 20))
C = pd.read_csv(S/"paired_comparisons.csv")
for _, r in C[C.scope=="seed-averaged"].iterrows():
    d = (pa[r.A] - pa[r.B]).values; lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    print(f"{r.A} - {r.B}: {d.mean():+.4f} (csv {r.mean_participant_diff_A_minus_B:+.4f}) CI [{lo:+.3f},{hi:+.3f}] better {(d<0).sum()}/20")
print("fold test participants", ref.groupby("f").pid.unique().apply(list).to_dict())
old = json.load(open(R/"pre_run_sha256.json")); old = old.get("files", old)  # hashes taken just before the final batch; later documentation edits show up here
ch = [f for f, h in old.items() if not os.path.exists(f) or hashlib.sha256(open(f,"rb").read()).hexdigest() != h]
print("existing files checked", len(old), "changed/missing", ch[:10])
# epoch-cap behaviour
for mm in ["A_dcl_earring","B_dcl_fusion","C_gate_emb_noaux","gate_emb"]:
    be = []
    for c in inv[inv.model==mm].checkpoint:
        hf = c.replace("best.pt","history.json")
        h = json.load(open(hf)); v = [x["val_mae"] for x in h]; be.append(int(np.argmin(v))+1)
    print(mm, "best epochs", be, "train h", round(inv[inv.model==mm].train_seconds.sum()/3600, 2), "n>=23", sum(b>=23 for b in be))
import subprocess
for n, a in [("sizes A/B/C GB", None)]:
    for d in ["A_dcl_earring","B_dcl_fusion","C_gate_emb_noaux"]:
        print(d, round(sum(p.stat().st_size for p in (R/d).rglob("*") if p.is_file())/1e6), "MB")

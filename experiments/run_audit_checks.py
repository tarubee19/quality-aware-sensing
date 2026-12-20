"""Additional checks from saved predictions only: fusion vs the BEST single-site baselines (not only ResNet earring), and parameter counts.
python -m experiments.run_audit_checks"""
import numpy as np, pandas as pd
from src.fusion.model import AdaptiveFusion
from src.baselines.models import HRRegressor

def load(pat):
    z = [np.load(pat % k) for k in range(5)]; return {q: np.concatenate([d[q] for d in z]) for q in ("pred", "y", "pid", "t0_ms")}
B = "results/baselines/predictions/"
M = {"dcl_earring_s0": load(B + "dcl_single_Earring_fold%d.npz"), "resnet_earring_s0": load(B + "resnet_single_Earring_fold%d.npz"),
     "resnet_early_s0": load(B + "resnet_early_fold%d.npz"), "dcl_early_s0": load(B + "dcl_early_fold%d.npz")}
for m in ("gate_emb", "proposed"):
    for s in (0, 1, 2):
        M[f"{m}_s{s}"] = load(f"results/fusion/predictions/{m}_fold%d_seed0.npz" if s == 0 else f"results/seeds/fusion_seed{s}/predictions/{m}_fold%d_seed{s}.npz")
M["fixed_uniform_s0"] = load("results/fusion/predictions/fixed_uniform_fold%d_seed0.npz")
ref = M["dcl_earring_s0"]; pid = ref["pid"]; order = np.unique(pid)
for k, d in M.items(): assert np.array_equal(d["pid"], pid) and np.array_equal(d["t0_ms"], ref["t0_ms"]) and np.allclose(d["y"], ref["y"]), k
pm = {k: np.array([np.abs(d["pred"] - d["y"])[pid == p].mean() for p in order]) for k, d in M.items()}
for m in ("gate_emb", "proposed"): pm[f"{m}_3seed"] = np.mean([pm[f"{m}_s{s}"] for s in (0, 1, 2)], 0)
rng = np.random.default_rng(0); rows = []
def cmp(a, b):
    d = pm[a] - pm[b]; bt = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    rows.append(dict(A=a, B=b, mean_participant_diff_A_minus_B=d.mean(), ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), n_A_better=int((d < 0).sum()), n=len(d),
                     pooled_mae_B=float(np.abs(M[b]["pred"] - M[b]["y"]).mean()) if b in M else np.nan))
for a in ("gate_emb_3seed", "proposed_3seed"):
    for b in ("resnet_earring_s0", "dcl_earring_s0", "resnet_early_s0"): cmp(a, b)
cmp("gate_emb_s0", "dcl_earring_s0"); cmp("proposed_s0", "dcl_earring_s0"); cmp("dcl_earring_s0", "resnet_earring_s0"); cmp("fixed_uniform_s0", "dcl_earring_s0")
T = pd.DataFrame(rows); T.to_csv("results/analysis/audit_vs_best_single.csv", index=False); print(T.round(3).to_string(index=False))
# capacity/ensembling control from existing predictions: average the 3 earring-only seeds (prediction ensemble, ~2.2M params in total)
def seedpat(s): return B + "resnet_single_Earring_fold%d.npz" if s == 0 else f"results/seeds/earring_seed{s}/predictions/resnet_single_Earring_fold%d_seed{s}.npz"
E = [load(seedpat(s)) for s in (0, 1, 2)]
assert all(np.array_equal(e["t0_ms"], ref["t0_ms"]) for e in E)
def add(name, preds):
    M[name] = dict(pred=np.mean(preds, 0), y=ref["y"], pid=pid); pm[name] = np.array([np.abs(M[name]["pred"] - ref["y"])[pid == p].mean() for p in order])
add("earring_ens3", [e["pred"] for e in E])
for m in ("gate_emb", "proposed"): add(f"{m}_ens3", [M[f"{m}_s{s}"]["pred"] for s in (0, 1, 2)])
add("dcl+resnet_earring_ens", [ref["pred"]] + [e["pred"] for e in E])
rows.clear()
cmp("earring_ens3", "resnet_earring_s0"); cmp("gate_emb_3seed", "earring_ens3"); cmp("proposed_3seed", "earring_ens3"); cmp("gate_emb_ens3", "earring_ens3"); cmp("proposed_ens3", "earring_ens3"); cmp("proposed_ens3", "dcl+resnet_earring_ens")
T2 = pd.DataFrame(rows); T2["pooled_mae_A"] = [float(np.abs(M[a]["pred"] - ref["y"]).mean()) if a in M else np.nan for a in T2.A]
T2.to_csv("results/analysis/audit_ensemble_control.csv", index=False); print(T2.round(3).to_string(index=False))
n = lambda m: sum(p.numel() for p in m.parameters())
for nm, m in [("ResNet single", HRRegressor("resnet", 1)), ("DCL single", HRRegressor("dcl", 1)), ("ResNet early4", HRRegressor("resnet", 4)),
              ("gate_emb", AdaptiveFusion(4, gate="emb", uncertainty="none")), ("proposed", AdaptiveFusion(4, gate="emb+q+motion", uncertainty="none"))]:
    print(f"{nm}: {n(m):,} parameters")

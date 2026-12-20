"""Three-seed summary (seeds 0,1,2) for Earring-only ResNet, gate_emb, proposed. Participant is the resampling unit.
Seed 0 = original results (untouched); seeds 1,2 = results/seeds/*. Tables -> results/tables/seeds_*.csv"""
import numpy as np, pandas as pd
from src.utils.stats import participant_stats, metrics_from_sums, make_resamples, bootstrap_metric, ci
SEEDS = [0, 1, 2]
def path(m, s, k):
    if m == "earring": return f"results/baselines/predictions/resnet_single_Earring_fold{k}.npz" if s == 0 else f"results/seeds/earring_seed{s}/predictions/resnet_single_Earring_fold{k}_seed{s}.npz"
    return f"results/fusion/predictions/{m}_fold{k}_seed0.npz" if s == 0 else f"results/seeds/fusion_seed{s}/predictions/{m}_fold{k}_seed{s}.npz"
def load(m, s):
    z = [np.load(path(m, s, k)) for k in range(5)]; return {q: np.concatenate([d[q] for d in z]) for q in ("pred", "y", "pid", "t0_ms")}
M = ["earring", "gate_emb", "proposed"]; D = {(m, s): load(m, s) for m in M for s in SEEDS}; ref = D[("earring", 0)]
for k, d in D.items(): assert np.array_equal(d["t0_ms"], ref["t0_ms"]) and np.array_equal(d["pid"], ref["pid"]) and np.allclose(d["y"], ref["y"]), k   # identical test windows/participants for every run
order = np.unique(ref["pid"]); idx = make_resamples(len(order), 2000); rng = np.random.default_rng(0)
S = {k: participant_stats(d["y"], d["pred"], d["pid"], order) for k, d in D.items()}; rows = []
for m in M:
    maes = []
    for s in SEEDS:
        lo, hi = ci(bootstrap_metric(S[(m, s)], idx)); v = float(metrics_from_sums(S[(m, s)].sum(0))["mae"]); maes.append(v); rows.append(dict(method=m, seed=s, mae=v, ci_lo=lo, ci_hi=hi))
    rows.append(dict(method=m, seed="mean+-sd", mae=float(np.mean(maes)), ci_lo=float(np.std(maes, ddof=1)), ci_hi=np.nan))
pd.DataFrame(rows).to_csv("results/tables/seeds_pooled_mae.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
# per-participant MAE averaged over seeds, then participant bootstrap of paired differences (seed-averaged)
pid = ref["pid"]; pm = {m: np.mean([[np.abs(D[(m, s)]["pred"] - D[(m, s)]["y"])[pid == p].mean() for p in order] for s in SEEDS], 0) for m in M}
pm_s = {(m, s): np.array([np.abs(D[(m, s)]["pred"] - D[(m, s)]["y"])[pid == p].mean() for p in order]) for m in M for s in SEEDS}
rows = []
for a, b in [("gate_emb", "earring"), ("proposed", "earring"), ("proposed", "gate_emb")]:
    d = pm[a] - pm[b]; bt = np.array([d[rng.integers(0, len(order), len(order))].mean() for _ in range(5000)])
    r = dict(A=a, B=b, scope="seed-averaged per-participant MAE", mean_diff=d.mean(), ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), n_participants_A_better=int((d < 0).sum()), n_participants=len(order)); rows.append(r)
    for s in SEEDS:
        d = pm_s[(a, s)] - pm_s[(b, s)]; bt = np.array([d[rng.integers(0, len(order), len(order))].mean() for _ in range(2000)])
        rows.append(dict(A=a, B=b, scope=f"seed {s}", mean_diff=d.mean(), ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), n_participants_A_better=int((d < 0).sum()), n_participants=len(order)))
pd.DataFrame(rows).to_csv("results/tables/seeds_paired_differences.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))

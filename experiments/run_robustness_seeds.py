"""Three-seed re-check of the exploratory seed-0 robustness findings (Phase 3). Participant = resampling unit. EXPLORATORY subgroup analyses.
Per-participant, per-stratum MAE is averaged over seeds 0,1,2; paired differences bootstrap participants. Output: results/analysis/seeds_*.csv"""
import numpy as np, pandas as pd
from experiments.report_seeds import D, M, SEEDS, ref, order   # (re-runs the seed summary on import; asserts identical test windows)
rng = np.random.default_rng(1); pid = ref["pid"]; y = ref["y"]; pidx = {p: np.where(pid == p)[0] for p in order}
mp = None
import glob
z = [np.load(f"results/fusion/predictions/proposed_fold{k}_seed0.npz") for k in range(5)]; mp = np.log10(np.concatenate([d["motion_power"] for d in z]) + 1e-6).mean(1)
mb = np.digitize(mp, np.quantile(mp, [1 / 3, 2 / 3]))
AE = {(m, s): np.abs(D[(m, s)]["pred"] - y) for m in M for s in SEEDS}
strata = {"all": np.ones(len(y), bool), "HR<70": y < 70, "HR 70-90": (y >= 70) & (y < 90), "HR 90-110": (y >= 90) & (y < 110), "HR>=110": y >= 110, "HR 110-140": (y >= 110) & (y < 140), "HR>=140": y >= 140,
          "motion low": mb == 0, "motion mid": mb == 1, "motion high": mb == 2}
rows = []
for lev, mask in strata.items():
    have = [p for p in order if mask[pidx[p]].sum() >= 20]
    if len(have) < 3: continue
    pm = {m: np.array([np.mean([AE[(m, s)][pidx[p]][mask[pidx[p]]].mean() for s in SEEDS]) for p in have]) for m in M}
    for a, b in [("gate_emb", "earring"), ("proposed", "earring"), ("proposed", "gate_emb")]:
        d = pm[a] - pm[b]; bt = np.array([d[rng.integers(0, len(have), len(have))].mean() for _ in range(2000)])
        rows.append(dict(stratum=lev, A=a, B=b, n_windows=int(mask.sum()), n_participants=len(have), mean_participant_diff_A_minus_B=d.mean(), ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), n_participants_A_better=int((d < 0).sum()),
                         exploratory=True))
T = pd.DataFrame(rows); T.to_csv("results/analysis/seeds_strata_paired.csv", index=False); print(T.round(3).to_string(index=False))
# tails: pooled percentiles per method averaged over seeds
tr = []
for m in M:
    for q in (50, 90, 95, 99): tr.append(dict(method=m, percentile=q, abs_error_bpm_mean_over_seeds=float(np.mean([np.percentile(AE[(m, s)], q) for s in SEEDS])), seed_sd=float(np.std([np.percentile(AE[(m, s)], q) for s in SEEDS], ddof=1))))
pd.DataFrame(tr).to_csv("results/analysis/seeds_error_percentiles.csv", index=False); print(pd.DataFrame(tr).round(3).to_string(index=False))

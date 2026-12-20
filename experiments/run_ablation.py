"""Quality-label threshold (tau) ablation: downstream HR error of proposed_unc trained with tau in {2.5,5,10}, same test windows/participants.
Reads saved predictions only. python -m experiments.run_ablation"""
import glob, numpy as np, pandas as pd, json
from src.utils.stats import participant_stats, metrics_from_sums, make_resamples, bootstrap_metric, ci, paired_diff
roots = {2.5: "results/ablation/tau2.5", 5.0: "results/fusion", 10.0: "results/ablation/tau10"}
def load(root):
    fs = [f"{root}/predictions/proposed_unc_fold{k}_seed0.npz" for k in range(5)]; z = [np.load(f) for f in fs]
    return {k: np.concatenate([d[k] for d in z]) for k in ("pred", "y", "pid", "t0_ms")}
D = {t: load(r) for t, r in roots.items()}
for t in (2.5, 10.0):
    assert np.array_equal(D[t]["t0_ms"], D[5.0]["t0_ms"]) and np.array_equal(D[t]["pid"], D[5.0]["pid"]) and np.allclose(D[t]["y"], D[5.0]["y"])
order = np.unique(D[5.0]["pid"]); idx = make_resamples(len(order), 2000)
M = {t: participant_stats(d["y"], d["pred"], d["pid"], order) for t, d in D.items()}; rows = []
for t in roots:
    lo, hi = ci(bootstrap_metric(M[t], idx)); m = metrics_from_sums(M[t].sum(0))
    row = dict(tau=t, mae=float(m["mae"]), ci_lo=lo, ci_hi=hi, rmse=float(m["rmse"]), r=float(m["r"]), n=len(D[t]["y"]), n_participants=len(order))
    if t != 5.0: d, l, h, pb = paired_diff(M[t], M[5.0], idx); row.update(diff_vs_tau5=d, diff_ci_lo=l, diff_ci_hi=h, ci_excludes_0=bool(l > 0 or h < 0))
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv("results/tables/ablation_tau_downstream.csv", index=False); print(T.round(3).to_string(index=False))

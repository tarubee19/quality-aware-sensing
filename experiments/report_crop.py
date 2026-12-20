"""Summarise cropped-window input-length sensitivity (Earring ResNet). Reads saved predictions only."""
import numpy as np, pandas as pd
from src.utils.stats import participant_stats, metrics_from_sums, make_resamples, bootstrap_metric, ci, paired_diff
def load(fn): z = [np.load(fn(k)) for k in range(5)]; return {k: np.concatenate([d[k] for d in z]) for k in ("pred", "y", "pid", "t0_ms")}
D = {8.0: load(lambda k: f"results/baselines/predictions/resnet_single_Earring_fold{k}.npz")}
for L in (6, 4): D[float(L)] = load(lambda k, L=L: f"results/ablation/crop_{L}s/predictions/resnet_single_Earring_crop{L}s_fold{k}.npz")
for L in (6.0, 4.0): assert np.array_equal(D[L]["t0_ms"], D[8.0]["t0_ms"]) and np.array_equal(D[L]["pid"], D[8.0]["pid"])
order = np.unique(D[8.0]["pid"]); idx = make_resamples(len(order), 2000); M = {L: participant_stats(d["y"], d["pred"], d["pid"], order) for L, d in D.items()}; rows = []
for L in (8.0, 6.0, 4.0):
    lo, hi = ci(bootstrap_metric(M[L], idx)); m = metrics_from_sums(M[L].sum(0)); r = dict(input_seconds=L, kind="full window" if L == 8 else "cropped (last L s of the 8 s window)", mae=float(m["mae"]), ci_lo=lo, ci_hi=hi, rmse=float(m["rmse"]), r=float(m["r"]))
    if L != 8.0: d, l, h, _ = paired_diff(M[L], M[8.0], idx); r.update(diff_vs_8s=d, diff_ci_lo=l, diff_ci_hi=h)
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv("results/tables/crop_sensitivity.csv", index=False); print(T.round(3).to_string(index=False))

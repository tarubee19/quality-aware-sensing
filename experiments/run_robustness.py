"""Phase-3 (exploratory) analysis: does fusion improve consistency/robustness beyond mean MAE? Participant-level, from saved seed-0 predictions only.
Participants are the resampling unit; windows are never treated as independent participants.
python -m experiments.run_robustness [--n_boot 2000]"""
import argparse, numpy as np, pandas as pd
from scipy.stats import binomtest
from pathlib import Path

REF = "resnet_single_Earring"; FUS = ["fixed_uniform", "gate_emb", "proposed", "proposed_unc"]
def load(name):
    pat = (f"results/baselines/predictions/{name}_fold%d.npz" if name.startswith("resnet") else f"results/fusion/predictions/{name}_fold%d_seed0.npz")
    z = [np.load(pat % k) for k in range(5)]; g = lambda k: np.concatenate([d[k] for d in z])
    return pd.DataFrame(dict(pid=g("pid"), t0=g("t0_ms"), y=g("y"), p=g("pred"), mp=np.log10(np.concatenate([d["motion_power"] for d in z]) + 1e-6).mean(1)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--out", default="results/analysis"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0); D = {m: load(m) for m in [REF] + FUS}; base = D[REF]
    for m in FUS: assert np.array_equal(D[m].t0.values, base.t0.values) and np.array_equal(D[m].pid.values, base.pid.values)
    pids = np.array(sorted(base.pid.unique())); P = len(pids); ae = {m: (d.p - d.y).abs().values for m, d in D.items()}
    pidx = {p: np.where(base.pid.values == p)[0] for p in pids}
    # ---- 1/2: participant-level improvement over earring-only
    rows = []
    pm = {m: np.array([ae[m][pidx[p]].mean() for p in pids]) for m in ae}
    for m in FUS:
        imp = pm[REF] - pm[m]; boot = np.array([imp[rng.integers(0, P, P)].mean() for _ in range(a.n_boot)]); bf = np.array([(imp[(i := rng.integers(0, P, P))] > 0).mean() for _ in range(a.n_boot)])
        k = int((imp > 0).sum()); rows.append(dict(method=m, n_participants=P, n_improved=k, frac_improved=k / P, frac_ci_lo=np.percentile(bf, 2.5), frac_ci_hi=np.percentile(bf, 97.5), mean_improvement_bpm=imp.mean(),
                                                  ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), median_improvement_bpm=float(np.median(imp)), worst_participant_change_bpm=float(imp.min()), best_participant_change_bpm=float(imp.max()),
                                                  sign_test_p=binomtest(k, P, 0.5).pvalue))
    pd.DataFrame(rows).to_csv(out / "participant_improvement.csv", index=False)
    pd.DataFrame({"pid": pids, **{f"mae_{m}": pm[m] for m in pm}}).assign(**{f"improve_{m}": pm[REF] - pm[m] for m in FUS}).to_csv(out / "participant_mae.csv", index=False)
    # ---- 3/4: error distribution (pooled windows; participant-bootstrap CI)
    qs = [50, 75, 90, 95, 99]; rows = []
    for m in ae:
        est = np.percentile(ae[m], qs); bs = np.empty((a.n_boot // 4, len(qs)))
        for b in range(len(bs)): bs[b] = np.percentile(ae[m][np.concatenate([pidx[p] for p in pids[rng.integers(0, P, P)]])], qs)
        for j, q in enumerate(qs): rows.append(dict(method=m, percentile=q, abs_error_bpm=est[j], ci_lo=np.percentile(bs[:, j], 2.5), ci_hi=np.percentile(bs[:, j], 97.5)))
        rows.append(dict(method=m, percentile="frac_within_5bpm", abs_error_bpm=float((ae[m] <= 5).mean()), ci_lo=np.nan, ci_hi=np.nan)); rows.append(dict(method=m, percentile="frac_over_10bpm", abs_error_bpm=float((ae[m] > 10).mean()), ci_lo=np.nan, ci_hi=np.nan))
    pd.DataFrame(rows).to_csv(out / "error_percentiles.csv", index=False)
    # ---- 5/6: strata (exploratory) - paired participant-level differences vs earring
    def strata(masks, label, fname):
        rows = []
        for lev, mask in masks.items():
            have = np.array([p for p in pids if mask[pidx[p]].sum() >= 20]); 
            if len(have) < 3: continue
            for m in FUS:
                d = np.array([(ae[REF][pidx[p]][mask[pidx[p]]] - ae[m][pidx[p]][mask[pidx[p]]]).mean() for p in have]); boot = np.array([d[rng.integers(0, len(have), len(have))].mean() for _ in range(a.n_boot)])
                rows.append(dict(stratum=label, level=lev, method=m, n_windows=int(mask.sum()), n_participants=len(have), mae_earring=float(ae[REF][mask].mean()), mae_method=float(ae[m][mask].mean()),
                                 mean_participant_improvement=d.mean(), ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), n_participants_improved=int((d > 0).sum())))
        pd.DataFrame(rows).to_csv(out / fname, index=False)
    y = base.y.values; strata({"<70": y < 70, "70-90": (y >= 70) & (y < 90), "90-110": (y >= 90) & (y < 110), ">=110": y >= 110, "110-140": (y >= 110) & (y < 140), ">=140": y >= 140}, "reference_HR_bpm", "by_hr_range.csv")
    q = np.quantile(base.mp.values, [1 / 3, 2 / 3]); mb = np.digitize(base.mp.values, q); strata({"low": mb == 0, "mid": mb == 1, "high": mb == 2}, "motion_tercile(global, mean log10 power over sites)", "by_motion.csv")
    print(pd.read_csv(out / "participant_improvement.csv").round(3).to_string(index=False))
if __name__ == "__main__": main()

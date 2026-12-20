"""ECG-referenced error analysis, independent of estimator-derived quality labels.
Reference = ECG-derived HR (`y`); ECG is NEVER a model input. Strata use only quantities that do not come from the
FFT-estimator label: motion power, reference HR level, and reference HR rate of change.
python -m experiments.run_ecg_error [--methods resnet_single_Ring,fusion:proposed_unc] [--n_boot 1000]"""
import argparse, glob, re
from pathlib import Path
import numpy as np, pandas as pd

def load(method):
    if method.startswith("fusion:"):
        files = sorted(glob.glob(f"results/fusion/predictions/{method[7:]}_fold*_seed0.npz")); site = None
    else:
        files = sorted(glob.glob(f"results/baselines/predictions/{method}_fold*.npz")); site = re.sub(r".*single_", "", method) if "single_" in method else None
    out = []
    for f in files:
        d = np.load(f); m = d["motion_power"]; mp = m[:, ["Earring", "Ring", "Watch", "Necklace"].index(site)] if site else m.mean(1)
        out.append(pd.DataFrame(dict(pid=d["pid"], t0=d["t0_ms"], y=d["y"], pred=d["pred"], motion=mp, fold=int(re.search(r"fold(\d)", f).group(1)))))
    return pd.concat(out, ignore_index=True) if out else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--methods", default="resnet_single_Earring,resnet_single_Ring,resnet_single_Watch,resnet_single_Necklace,resnet_early,fusion:fixed_uniform,fusion:proposed_unc")
    ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--out", default="results/tables"); a = ap.parse_args()
    rng = np.random.default_rng(0); rows = []
    for m in a.methods.split(","):
        df = load(m)
        if df is None: print("skip (no predictions)", m); continue
        df = df.sort_values(["pid", "t0"]); df["ae"] = (df.pred - df.y).abs()
        dt = df.groupby("pid").t0.diff().clip(lower=1) / 1000.0
        df["dhr"] = (df.groupby("pid").y.diff().abs() / dt).fillna(0)       # reference HR change rate (bpm/s)
        df["mot_bin"] = df.groupby("pid").motion.transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
        df["hr_bin"] = pd.cut(df.y, [0, 70, 90, 110, 140, 250], labels=["<70", "70-90", "90-110", "110-140", ">140"])
        df["dhr_bin"] = pd.cut(df.dhr, [-1, .05, .2, 1, 1e9], labels=["stable", "slow", "moderate", "fast"])
        for strat in ["mot_bin", "hr_bin", "dhr_bin"]:
            for lev, g in df.groupby(strat, observed=True):
                pids = g.pid.unique(); per = g.groupby("pid").ae.agg(["mean", "size"])
                est = per["mean"].mean()
                bs = [per["mean"].loc[rng.choice(pids, len(pids))].mean() for _ in range(a.n_boot)]
                rows.append(dict(method=m, stratum=strat, level=str(lev), n_windows=len(g), n_participants=len(pids),
                                 mae_participant_mean=est, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                                 frac_within5=float((g.ae <= 5).mean())))
        print(m, "folds", sorted(df.fold.unique()), "n", len(df))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/ecg_referenced_error.csv", index=False); print("wrote", f"{a.out}/ecg_referenced_error.csv")
if __name__ == "__main__": main()

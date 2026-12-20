"""Collect saved predictions of all methods -> master/per-site/per-motion/per-participant tables + figures.
python -m experiments.aggregate [--roots results/baselines results/fusion] [--out results]
Only reads saved predictions; every number in the report is traceable to these files."""
import argparse, glob, re, json
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.utils.stats import participant_stats, metrics_from_sums, participant_mean_metrics, make_resamples, bootstrap_metric, ci, paired_diff

SITES = ["Earring", "Ring", "Watch", "Necklace"]


def load_predictions(roots):
    """-> {method: {seed: dict(y,pred,pid,t0,motion(N,S),...)}} concatenated over folds in fold order."""
    groups = defaultdict(lambda: defaultdict(list))
    for root in roots:
        for f in sorted(glob.glob(str(Path(root) / "predictions" / "*.npz"))):
            b = Path(f).stem; m = re.match(r"(.+)_fold(\d+)(?:_seed(\d+))?$", b)
            if not m: continue
            groups[m.group(1)][int(m.group(3) or 0)].append((int(m.group(2)), f))
    out = {}
    for meth, seeds in groups.items():
        out[meth] = {}
        for s, items in seeds.items():
            zs = [np.load(f, allow_pickle=False) for _, f in sorted(items)]
            d = {k: np.concatenate([z[k] for z in zs]) for k in ("pred", "y", "pid", "t0_ms", "motion_power") if k in zs[0].files}
            for k in ("w", "y_site", "logvar", "q_ext", "fft_err", "weights", "purity", "q_logit"):
                if k in zs[0].files and zs[0][k].ndim >= 1 and len(zs[0][k]) == len(zs[0]["y"]): d[k] = np.concatenate([z[k] for z in zs])
            d["nfolds"] = len(zs); out[meth][s] = d
    return out


def common_index(preds):
    """Verify all methods are evaluated on identical (pid,t0) windows; return reference key arrays of the largest consistent group."""
    keys = {m: (v[min(v)]["pid"], v[min(v)]["t0_ms"]) for m, v in preds.items()}
    ref = max(keys.items(), key=lambda kv: len(kv[1][0]))[1]
    return ref, {m: (len(k[0]) == len(ref[0]) and np.array_equal(k[0], ref[0]) and np.array_equal(k[1], ref[1])) for m, k in keys.items()}


def summarize(preds, out_dir, n_boot=2000):
    out_dir = Path(out_dir); (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    ref, ok = common_index(preds); order = np.unique(ref[0]); idx = make_resamples(len(order), n_boot, 0)
    rows, MS = [], {}
    for meth, seeds in sorted(preds.items()):
        if not ok[meth]: print(f"WARNING: {meth} not on the common window set; skipped from master table"); continue
        per_seed = []
        for s, d in sorted(seeds.items()):
            M = participant_stats(d["y"], d["pred"], d["pid"], order); per_seed.append(M)
        M = per_seed[0]; MS[meth] = per_seed
        ms = [metrics_from_sums(m.sum(0)) for m in per_seed]; pm = [participant_mean_metrics(m) for m in per_seed]
        boot = bootstrap_metric(per_seed[0], idx, "mae"); lo, hi = ci(boot)
        rows.append(dict(method=meth, n_seeds=len(per_seed), n_windows=int(per_seed[0][:, 0].sum()),
                         mae=np.mean([m["mae"] for m in ms]), mae_seed_sd=np.std([m["mae"] for m in ms]), mae_ci_lo=lo, mae_ci_hi=hi,
                         rmse=np.mean([m["rmse"] for m in ms]), r=np.mean([m["r"] for m in ms]),
                         mae_participant_mean=np.mean([p["mae"] for p in pm]),
                         mae_participant_sd=float(np.std(metrics_from_sums(per_seed[0])["mae"], ddof=1))))
    T = pd.DataFrame(rows).sort_values("mae"); T.to_csv(out_dir / "tables" / "master_comparison.csv", index=False)
    return T, MS, order, idx, ref


def paired_table(MS, idx, pairs, path):
    rows = []
    for a, b in pairs:
        if a in MS and b in MS:
            d, lo, hi, pbetter = paired_diff(MS[a][0], MS[b][0], idx); rows.append(dict(A=a, B=b, mae_A_minus_B=d, ci_lo=lo, ci_hi=hi, frac_boot_A_better=pbetter,
                                                                                   ci_excludes_0=bool(lo > 0 or hi < 0)))
    pd.DataFrame(rows).to_csv(path, index=False); return pd.DataFrame(rows)


def by_motion(preds, ref, out_path, n_bins=3):
    """MAE per motion level. Motion level = tertile of mean log10 motion power across the 4 sites (same bins for every method)."""
    d0 = next(iter(next(iter(preds.values())).values())); mp = np.log10(d0["motion_power"] + 1e-6).mean(1)
    edges = np.quantile(mp, np.linspace(0, 1, n_bins + 1)[1:-1]); b = np.digitize(mp, edges); rows = []
    for meth, seeds in preds.items():
        d = seeds[min(seeds)]
        if len(d["y"]) != len(mp): continue
        for k in range(n_bins): m = b == k; rows.append(dict(method=meth, motion_bin=["low", "mid", "high"][k] if n_bins == 3 else k, n=int(m.sum()),
                                                            mae=float(np.mean(np.abs(d["pred"][m] - d["y"][m]))), motion_lo=float(mp[m].min()), motion_hi=float(mp[m].max())))
    pd.DataFrame(rows).to_csv(out_path, index=False); return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--roots", nargs="+", default=["results/baselines", "results/fusion"]); ap.add_argument("--out", default="results")
    ap.add_argument("--n_boot", type=int, default=2000); a = ap.parse_args()
    preds = load_predictions(a.roots); T, MS, order, idx, ref = summarize(preds, a.out, a.n_boot)
    print(T.round(3).to_string(index=False))
    pairs = [("fixed_uniform", "resnet_single_Earring"), ("fixed_uniform", "resnet_early"), ("resnet_early", "resnet_single_Earring"),
             ("proposed", "fixed_uniform"), ("proposed_unc", "fixed_uniform"), ("gate_emb", "fixed_uniform"), ("gate_quality", "fixed_uniform"),
             ("gate_emb_q", "fixed_uniform"), ("gate_q_motion", "fixed_uniform"), ("qdirect", "fixed_uniform"), ("proposed", "gate_emb"),
             ("proposed", "gate_quality"), ("proposed_unc", "proposed"), ("proposed", "resnet_early"), ("proposed", "resnet_single_Earring"),
             ("proposed", "resnet_late_fixedw"), ("dcl_early", "dcl_single_Earring"), ("proposed", "dcl_early")]
    P = paired_table(MS, idx, pairs, Path(a.out) / "tables" / "paired_differences.csv"); print(P.round(3).to_string(index=False))
    by_motion(preds, ref, Path(a.out) / "tables" / "mae_by_motion.csv")


if __name__ == "__main__":
    main()

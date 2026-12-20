"""Phase 6: does accelerometer-derived information add anything beyond PPG-only quality features?
 (a) motion distribution per site, (b) quality & FFT error vs motion level, (c) paired participant-bootstrap of AUROC(ppg+motion) - AUROC(ppg_only),
 (d) motion-feature-only quality predictor (is motion alone informative?).
python -m experiments.run_motion --config configs/motion.yaml"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.data.dataset import SITES
from src.quality.features import FEATURE_NAMES
from src.quality.labels import hr_error, binary_labels
from src.quality.models import fit_gbm, predict_q, MOTION_COLS, PPG_COLS
from experiments.common import load_cfg, make_splits
from experiments.run_quality import get_feats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/motion.yaml")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved outputs, without fitting any model"); a = ap.parse_args()
    cfg = load_cfg(a.config); out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        mp = np.stack([np.load(out / f"quality_preds_{site}.npz")["motion_power"] for site in SITES], 1)
        return plot(pd.read_csv(out / "motion_vs_quality.csv"), mp)
    folds, _ = make_splits(cfg); fc = Path("data/features")
    variants = {"ppg_only": PPG_COLS, "ppg+motion": list(range(len(FEATURE_NAMES))), "motion_only": MOTION_COLS}
    store = {v: {s: [] for s in range(4)} for v in variants}; ys = {s: [] for s in range(4)}; pids = []; mps = []; errs = []
    for f in folds:
        tr = get_feats(cfg, f["train"], cfg["train_stride"], fc); te = get_feats(cfg, f["test"], cfg["test_stride"], fc)
        etr, ete = hr_error(tr["F"][:, :, 0], tr["hr"]), hr_error(te["F"][:, :, 0], te["hr"]); pids.append(te["pid"]); mps.append(te["motion_power"]); errs.append(ete)
        for s in range(4):
            ytr = binary_labels(etr[:, s], cfg["tau"]); ys[s].append(binary_labels(ete[:, s], cfg["tau"]))
            for v, cols in variants.items():
                m = fit_gbm(tr["F"][:, s][:, cols], ytr, "clf", cfg["gbm"], 0); store[v][s].append(predict_q(m, te["F"][:, s][:, cols], "clf"))
        print("fold", f["fold"], "done", flush=True)
    pid = np.concatenate(pids); mp = np.concatenate(mps); err = np.concatenate(errs); users = np.unique(pid); rng = np.random.RandomState(0)
    idxs = {u: np.where(pid == u)[0] for u in users}; rows = []
    for s, site in enumerate(SITES):
        y = np.concatenate(ys[s]); P = {v: np.concatenate(store[v][s]) for v in variants}
        base = {v: roc_auc_score(y, P[v]) for v in variants}
        d = []
        for _ in range(cfg["n_boot"]):
            ii = np.concatenate([idxs[u] for u in rng.choice(users, len(users), replace=True)])
            if len(np.unique(y[ii])) < 2: continue
            d.append(roc_auc_score(y[ii], P["ppg+motion"][ii]) - roc_auc_score(y[ii], P["ppg_only"][ii]))
        d = np.array(d); rows.append(dict(site=site, **{f"auroc_{v}": base[v] for v in variants}, d_auroc_motion_added=base["ppg+motion"] - base["ppg_only"],
                                          d_ci_lo=float(np.percentile(d, 2.5)), d_ci_hi=float(np.percentile(d, 97.5)), prevalence=float(y.mean())))
        np.savez(out / f"quality_preds_{site}.npz", y=y, pid=pid, motion_power=mp[:, s], err=err[:, s], **{f"p_{v}": P[v] for v in variants})
    T = pd.DataFrame(rows); T.to_csv(out / "motion_adds_to_quality.csv", index=False); print(T.round(4).to_string(index=False))
    # motion level vs quality / FFT error (tertiles of site-specific motion)
    rows = []
    for s, site in enumerate(SITES):
        m = np.log10(mp[:, s] + 1e-6); edges = np.quantile(m, [0, .2, .4, .6, .8, 1.0]); b = np.clip(np.digitize(m, edges[1:-1]), 0, 4); y = np.concatenate(ys[s])
        for k in range(5):
            sel = b == k; rows.append(dict(site=site, motion_quintile=k + 1, n=int(sel.sum()), log10_motion_med=float(np.median(m[sel])), frac_acceptable=float(y[sel].mean()),
                                           fft_mae=float(err[sel, s].mean()), fft_median_err=float(np.median(err[sel, s]))))
    T2 = pd.DataFrame(rows); T2.to_csv(out / "motion_vs_quality.csv", index=False)
    plot(T2, mp)
    print(T2.round(3).to_string(index=False))


def plot(T2, mp):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for s, site in enumerate(SITES):
        r = T2[T2.site == site]
        ax[0].plot(r.motion_quintile, r.frac_acceptable, "o-", label=site); ax[1].plot(r.motion_quintile, r.fft_median_err, "o-", label=site)
        ax[2].hist(np.log10(mp[:, s] + 1e-6), bins=60, alpha=.45, label=site, density=True)
    ax[0].set_title("Acceptable windows vs motion"); ax[0].set_ylabel("fraction with FFT error <= 5 bpm")
    ax[1].set_title("FFT heart-rate error vs motion"); ax[1].set_ylabel("median absolute error (bpm)")
    for x in ax[:2]: x.set_xlabel("site-specific motion quintile (1 = lowest)"); x.legend(fontsize=7)
    ax[2].set_title("Distribution of motion power"); ax[2].set_xlabel("log10 motion power (native units$^2$)"); ax[2].set_ylabel("density"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("results/figures/motion_vs_quality.png", dpi=130)

if __name__ == "__main__":
    main()

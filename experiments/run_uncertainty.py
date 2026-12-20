"""Phase 8: uncertainty quality, calibration (validation-fitted scalar), risk-coverage / selective prediction vs alternative confidence scores.
python -m experiments.run_uncertainty --config configs/uncertainty.yaml"""
import argparse, glob, re
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.stats import spearmanr, norm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src.utils.metrics import risk_coverage, aurc, gaussian_calibration


def load(cfg, seed=0):
    fs = sorted(glob.glob(f"{cfg['pred_root']}/predictions/{cfg['model']}_fold*_seed{seed}.npz"), key=lambda f: int(re.search(r"fold(\d+)", f).group(1)))
    zs = [np.load(f) for f in fs]; cat = lambda k: np.concatenate([z[k] for z in zs])
    return {k: cat(k) for k in ("pred", "y", "pid", "logvar", "q_ext", "y_site", "w", "motion_power")}, [dict(vp=z["val_pred"], vy=z["val_y"], vlv=z["val_logvar"]) for z in zs]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/uncertainty.yaml"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True); Path("results/figures").mkdir(parents=True, exist_ok=True)
    d, vals = load(cfg, a.seed); y, p = d["y"], d["pred"]; err = np.abs(y - p); sigma = np.exp(0.5 * d["logvar"])
    # per-fold validation-fitted variance scale s (s^2 = mean (y-mu)^2/sigma^2 on validation PARTICIPANTS); applied to that fold's test windows
    fold_sizes = [len(np.load(f)["y"]) for f in sorted(glob.glob(f"{cfg['pred_root']}/predictions/{cfg['model']}_fold*_seed{a.seed}.npz"), key=lambda f: int(re.search(r'fold(\d+)', f).group(1)))]
    scale = np.concatenate([np.full(n, np.sqrt(np.mean((v["vy"] - v["vp"]) ** 2 / np.exp(v["vlv"])))) for n, v in zip(fold_sizes, vals)]); sig_cal = sigma * scale
    scores = {"learned_sigma": sigma,
              "site_disagreement (std of site preds)": d["y_site"].std(1),
              "low_quality (1 - weighted q)": 1 - (d["w"] * d["q_ext"]).sum(1),
              "motion (log power, mean sites)": np.log10(d["motion_power"] + 1e-6).mean(1),
              "random": np.random.RandomState(0).rand(len(y)), "oracle (|error|)": err}
    rows = []
    for k, sc in scores.items():
        cov, risk = risk_coverage(err, sc); r = dict(score=k, aurc=aurc(err, sc), spearman_with_abs_err=float(spearmanr(sc, err)[0]) if k != "oracle (|error|)" else 1.0)
        for c in cfg["coverages"]: r[f"mae@{int(c*100)}%"] = float(risk[int(c * len(err)) - 1])
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(out / "selective_prediction.csv", index=False); print(T.round(3).to_string(index=False))
    # participant-bootstrap CI of MAE@coverage for the learned sigma vs random
    users = np.unique(d["pid"]); rng = np.random.RandomState(0); idx = {u: np.where(d["pid"] == u)[0] for u in users}; ci_rows = []; boots = {c: [] for c in cfg["coverages"]}
    for _ in range(cfg["n_boot"]):
        ii = np.concatenate([idx[u] for u in rng.choice(users, len(users), replace=True)]); e, s_ = err[ii], sigma[ii]; o = np.argsort(s_)
        for c in cfg["coverages"]: boots[c].append(e[o[:max(int(c * len(ii)), 1)]].mean())
    for c in cfg["coverages"]: ci_rows.append(dict(coverage=c, mae=float(np.mean(err[np.argsort(sigma)[:int(c * len(err))]])), lo=float(np.percentile(boots[c], 2.5)), hi=float(np.percentile(boots[c], 97.5))))
    pd.DataFrame(ci_rows).to_csv(out / "selective_mae_ci.csv", index=False)
    # calibration (nominal vs empirical central-interval coverage), raw vs validation-recalibrated
    lv, emp_raw, ce_raw = gaussian_calibration(y, p, sigma); _, emp_cal, ce_cal = gaussian_calibration(y, p, sig_cal)
    nll = lambda s_: float(np.mean(0.5 * np.log(2 * np.pi * s_ ** 2) + 0.5 * (y - p) ** 2 / s_ ** 2))
    cal = dict(calibration_error_raw=ce_raw, calibration_error_recalibrated=ce_cal, nll_raw=nll(sigma), nll_recal=nll(sig_cal), median_scale=float(np.median(scale)),
               mae=float(err.mean()), mean_sigma=float(sigma.mean()), n=int(len(y)))
    pd.Series(cal).to_csv(out / "calibration_summary.csv"); print(cal)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for k, sc in scores.items(): cov, risk = risk_coverage(err, sc); ax[0].plot(cov, risk, label={"learned_sigma": "learned uncertainty", "site_disagreement (std of site preds)": "disagreement between sites", "low_quality (1 - weighted q)": "low quality score", "motion (log power, mean sites)": "motion power", "oracle (|error|)": "oracle (true error)"}.get(k, k))
    ax[0].set_xlabel("coverage (fraction retained)"); ax[0].set_ylabel("MAE of retained predictions (bpm)"); ax[0].set_title("Risk-coverage"); ax[0].legend(fontsize=6)
    ax[1].plot([0, 1], [0, 1], "k--"); ax[1].plot(lv, emp_raw, "o-", label=f"raw (CE={ce_raw:.3f})"); ax[1].plot(lv, emp_cal, "s-", label=f"val-recalibrated (CE={ce_cal:.3f})")
    ax[1].set_xlabel("nominal coverage"); ax[1].set_ylabel("empirical coverage"); ax[1].set_title("Calibration (Gaussian intervals)"); ax[1].legend(fontsize=7)
    qs = np.quantile(sigma, np.linspace(0, 1, 11)); b = np.clip(np.digitize(sigma, qs[1:-1]), 0, 9); ax[2].plot(range(1, 11), [err[b == k].mean() for k in range(10)], "o-")
    ax[2].set_xlabel("predicted-sigma decile"); ax[2].set_ylabel("observed MAE (bpm)"); ax[2].set_title("Error vs predicted uncertainty"); plt.tight_layout()
    plt.savefig("results/figures/uncertainty.png", dpi=130)


if __name__ == "__main__":
    main()

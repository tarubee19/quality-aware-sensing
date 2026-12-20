"""Tables + figures for Phase 5 from results/quality (no retraining)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
from src.data.dataset import SITES
from src.utils.metrics import expected_calibration_error


def main(root="results/quality", figdir="results/figures"):
    root = Path(root); Path(figdir).mkdir(parents=True, exist_ok=True); R = pd.DataFrame(json.load(open(root / "quality_results.json")))
    g = R.groupby(["variant", "tau", "site"])[["auroc", "auprc", "precision", "recall", "f1", "brier", "ece", "prevalence", "fft_mae"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]; g = g.reset_index(); g.to_csv("results/tables/quality_by_site_tau_variant.csv", index=False)
    print(g[g.variant == "ppg+motion"][["tau", "site", "auroc_mean", "auroc_std", "auprc_mean", "f1_mean", "prevalence_mean"]].round(3).to_string(index=False))
    # pooled curves at primary tau
    fig, ax = plt.subplots(2, 4, figsize=(16, 7)); rows = []
    for j, s in enumerate(SITES):
        fs = sorted(glob.glob(str(root / f"pred_fold*_{s}.npz"))); zs = [np.load(f) for f in fs]
        y = np.concatenate([z["y"] for z in zs]); p = np.concatenate([z["prob"] for z in zs]); pid = np.concatenate([z["pid"] for z in zs])
        pred = np.concatenate([z["prob"] >= float(z["thr"]) for z in zs])      # each fold's validation-chosen threshold
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        ax[0, j].plot(fpr, tpr); ax[0, j].plot([0, 1], [0, 1], "k--"); ax[0, j].set_xlabel("false positive rate"); ax[0, j].set_ylabel("true positive rate"); ax[0, j].set_title(f"{s} ROC (AUROC {roc_auc_score(y, p):.3f})")
        ax[1, j].plot(rc, pr); ax[1, j].axhline(y.mean(), color="k", ls="--"); ax[1, j].set_xlabel("recall"); ax[1, j].set_ylabel("precision"); ax[1, j].set_title(f"{s} PR (AUPRC {average_precision_score(y, p):.3f}, prev {y.mean():.2f})")
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        pu = {u: roc_auc_score(y[pid == u], p[pid == u]) for u in np.unique(pid) if len(np.unique(y[pid == u])) == 2}
        rows.append(dict(site=s, tn=tn, fp=fp, fn=fn, tp=tp, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), pooled_auroc=roc_auc_score(y, p), pooled_auprc=average_precision_score(y, p),
                         ece=expected_calibration_error(p, y), participant_auroc_median=float(np.median(list(pu.values()))), participant_auroc_min=float(np.min(list(pu.values()))), n_participants_scored=len(pu)))
    fig.suptitle("Predicting the quality label: ROC (top) and precision-recall (bottom)"); plt.tight_layout(); plt.savefig(f"{figdir}/quality_roc_pr.png", dpi=120); plt.close()
    pd.DataFrame(rows).to_csv("results/tables/quality_pooled_primary_tau.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
    # confusion matrices + reliability
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for j, s in enumerate(SITES):
        zs = [np.load(f) for f in sorted(glob.glob(str(root / f"pred_fold*_{s}.npz")))]; y = np.concatenate([z["y"] for z in zs]); p = np.concatenate([z["prob"] for z in zs])
        pred = np.concatenate([z["prob"] >= float(z["thr"]) for z in zs]); cm = confusion_matrix(y, pred, normalize="true")
        ax[0, j].imshow(cm, vmin=0, vmax=1, cmap="Blues"); [ax[0, j].text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center") for a in range(2) for b in range(2)]
        ax[0, j].set_xticks([0, 1], ["pred poor", "pred ok"]); ax[0, j].set_yticks([0, 1], ["true poor", "true ok"]); ax[0, j].set_title(f"{s} (row-normalised)")
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9); ax[1, j].plot([0, 1], [0, 1], "k--")
        ax[1, j].plot([p[idx == k].mean() for k in range(10) if (idx == k).any()], [y[idx == k].mean() for k in range(10) if (idx == k).any()], "o-"); ax[1, j].set_title(f"{s} reliability"); ax[1, j].set_xlabel("predicted P(acceptable)"); ax[1, j].set_ylabel("observed fraction acceptable")
    fig.suptitle("Quality-label classifier: confusion matrices (top) and reliability (bottom)"); plt.tight_layout(); plt.savefig(f"{figdir}/quality_confusion_calibration.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()

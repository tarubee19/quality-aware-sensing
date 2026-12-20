"""Phase 5/6: signal-quality estimation (feature-based GBM) incl. threshold sensitivity and motion ablation.
python -m experiments.run_quality --config configs/quality.yaml"""
import argparse, json, time
from pathlib import Path
import numpy as np
from src.data.dataset import SITES, load_set, save_json
from src.quality.features import window_features, FEATURE_NAMES
from src.quality.labels import hr_error, binary_labels, continuous_target
from src.quality.models import fit_gbm, predict_q, best_f1_threshold, clf_metrics, MOTION_COLS, PPG_COLS
from experiments.common import load_cfg, make_splits

KEYS = ["green_z", "ir_z", "acc", "g_mean", "g_std", "ir_mean", "ir_std", "motion_power", "acc_mean_mag", "hr", "t0_ms"]


def get_feats(cfg, pids, stride, cache_dir):
    f = Path(cache_dir) / f"feats_{'-'.join(pids)}_s{stride}.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    d = load_set(cfg["_data"]["cache_root"], pids, stride, keys=KEYS); F = window_features(d)
    out = dict(F=F, hr=d["hr"], pid=d["pid"], t0_ms=d["t0_ms"], motion_power=d["motion_power"]); f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/quality.yaml"); ap.add_argument("--folds", default=None)
    ap.add_argument("--participants", default=None); ap.add_argument("--out_dir", default=None); a = ap.parse_args()
    cfg = load_cfg(a.config); out = Path(a.out_dir or cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    folds, _ = make_splits(cfg, a.participants.split(",") if a.participants else None); save_json(folds, out / "folds.json")
    fc = Path("data/features"); rows = []
    for f in folds:
        if a.folds and str(f["fold"]) not in a.folds.split(","): continue
        tr = get_feats(cfg, f["train"], cfg["train_stride"], fc); va = get_feats(cfg, f["val"], cfg["val_stride"], fc)
        te = get_feats(cfg, f["test"], cfg["test_stride"], fc)
        etr, eva, ete = (hr_error(d["F"][:, :, 0], d["hr"]) for d in (tr, va, te))
        for variant, cols in [("ppg+motion", list(range(len(FEATURE_NAMES)))), ("ppg_only", PPG_COLS)]:
            for tau in cfg["taus"]:
                for kind in ["clf"]:
                    for s, site in enumerate(SITES):
                        t0 = time.time(); ytr, yva, yte = (binary_labels(e[:, s], tau) for e in (etr, eva, ete))
                        if ytr.min() == ytr.max():
                            continue
                        m = fit_gbm(tr["F"][:, s][:, cols], ytr, kind, cfg["gbm"], cfg["seed"])
                        pva = predict_q(m, va["F"][:, s][:, cols], kind); pte = predict_q(m, te["F"][:, s][:, cols], kind)
                        thr = best_f1_threshold(pva, yva) if yva.min() != yva.max() else 0.5   # threshold from VALIDATION only
                        r = clf_metrics(pte, yte, thr); r.update(fold=f["fold"], site=site, tau=tau, variant=variant, fft_mae=float(ete[:, s].mean()))
                        rows.append(r)
                        if tau == cfg["primary_tau"] and variant == "ppg+motion":
                            np.savez(out / f"pred_fold{f['fold']}_{site}.npz", prob=pte, y=yte, err=ete[:, s], pid=te["pid"], thr=thr, hr=te["hr"],
                                     motion_power=te["motion_power"])
                        print(f"fold{f['fold']} {site} tau={tau} {variant}: AUROC {r['auroc']:.3f} AUPRC {r['auprc']:.3f} F1 {r['f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(rows, open(out / "quality_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()

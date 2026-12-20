"""Phase 7/8/9: adaptive fusion variants (gate ablations) with optional uncertainty head.
python -m experiments.run_fusion --config configs/fusion.yaml [--variants proposed,fixed_uniform] [--folds 0]"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from src.data.dataset import SITES, load_set, save_json
from src.fusion.model import AdaptiveFusion, fusion_loss, site_dropout_mask
from src.quality.labels import hr_error, binary_labels
from src.quality.models import fit_gbm, predict_q, oof_scores, PPG_COLS
from src.training.engine import fit, predict, get_device, env_info
from src.utils.metrics import hr_metrics
from experiments.common import load_cfg, make_splits, git_rev
from experiments.run_quality import get_feats

KEYS = ["green_z", "acc", "motion_power", "hr", "t0_ms"]


def build_inputs(cfg, pids, stride, F, q):
    d = load_set(cfg["_data"]["cache_root"], pids, stride, keys=KEYS); N, S = d["green_z"].shape[:2]
    err = hr_error(F[:, :, 0], d["hr"]); qlab = binary_labels(err, cfg["tau"]).astype(np.float32)
    T = dict(x=torch.from_numpy(d["green_z"]), acc=torch.from_numpy(d["acc"]), q=torch.from_numpy(q.astype(np.float32)),
             mp=torch.from_numpy(np.log10(d["motion_power"] + 1e-6).astype(np.float32)), mask=torch.ones(N, S), qlab=torch.from_numpy(qlab))
    return T, d, err


def make_fns(cfg_loss, unc, dropout):
    def train_fwd(m, b):
        if m.training and dropout > 0: b["mask"] = site_dropout_mask(b["x"].shape[0], b["x"].shape[1], dropout, b["x"].device)
        return m(b)

    def eval_fwd(m, b): return m(b)["mu"]
    lc = dict(cfg_loss, unc=unc)
    return train_fwd, eval_fwd, (lambda o, y, b: fusion_loss(o, y, b, lc))


@torch.no_grad()
def predict_full(model, T, device, mask=None, bs=2048):
    model.eval(); n = len(T["x"]); acc = {}
    for i in range(0, n, bs):
        b = {k: v[i:i + bs].to(device).float() for k, v in T.items()}
        if mask is not None: b["mask"] = torch.as_tensor(mask, device=device).float().expand(len(b["x"]), -1).contiguous()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            o = model(b)
        for k, v in o.items(): acc.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/fusion.yaml"); ap.add_argument("--folds", default=None)
    ap.add_argument("--variants", default=None); ap.add_argument("--seeds", default=None); ap.add_argument("--participants", default=None)
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--out_dir", default=None); ap.add_argument("--n_folds", type=int, default=None); ap.add_argument("--tau", type=float, default=None); a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.epochs: cfg["epochs"] = a.epochs
    if a.n_folds: cfg["n_folds"] = a.n_folds
    if a.tau: cfg["tau"] = a.tau   # quality-label threshold ablation; use with --out_dir results/ablation/tau{tau}
    out = Path(a.out_dir or cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True); dev = get_device()
    folds, nw = make_splits(cfg, a.participants.split(",") if a.participants else None)
    save_json(dict(folds=folds, cfg={k: v for k, v in cfg.items() if k != "_data"}, env=env_info(), git=git_rev()), out / "splits_and_config.json")
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds"]; fc = Path("data/features")
    for f in folds:
        if a.folds and str(f["fold"]) not in a.folds.split(","): continue
        Ftr, Fva, Fte = (get_feats(cfg, f[k], cfg[s], fc) for k, s in [("train", "train_stride"), ("val", "val_stride"), ("test", "test_stride")])
        # quality scores from PPG-only features (motion enters only through the motion encoder -> clean ablation)
        etr = hr_error(Ftr["F"][:, :, 0], Ftr["hr"]); ytr_q = binary_labels(etr, cfg["tau"])
        qtr = oof_scores(Ftr["F"], ytr_q, Ftr["pid"], PPG_COLS, cfg["gbm"], cfg["inner_folds"], seed=f["fold"])
        qva, qte = np.zeros(Fva["F"].shape[:2], np.float32), np.zeros(Fte["F"].shape[:2], np.float32)
        for s in range(4):
            m = fit_gbm(Ftr["F"][:, s][:, PPG_COLS], ytr_q[:, s], "clf", cfg["gbm"], 0)
            qva[:, s] = predict_q(m, Fva["F"][:, s][:, PPG_COLS], "clf"); qte[:, s] = predict_q(m, Fte["F"][:, s][:, PPG_COLS], "clf")
        Ttr, dtr, _ = build_inputs(cfg, f["train"], cfg["train_stride"], Ftr["F"], qtr)
        Tva, dva, _ = build_inputs(cfg, f["val"], cfg["val_stride"], Fva["F"], qva)
        Tte, dte, ete = build_inputs(cfg, f["test"], cfg["test_stride"], Fte["F"], qte)
        ytr, yva = torch.from_numpy(dtr["hr"]).float(), torch.from_numpy(dva["hr"]).float()
        print(f"fold {f['fold']}: train {len(ytr)} val {len(yva)} test {len(dte['hr'])}", flush=True)
        for seed in seeds:
            for name, v in cfg["variants"].items():
                if a.variants and name not in a.variants.split(","): continue
                tag = f"{name}_fold{f['fold']}_seed{seed}"; pf = out / "predictions" / f"{tag}.npz"
                if pf.exists(): continue
                torch.manual_seed(seed)
                model = AdaptiveFusion(4, gate=v["gate"], fuse=v["fuse"], uncertainty=v["uncertainty"])
                tf, ef, lf = make_fns(cfg["loss"], v["uncertainty"], cfg["site_dropout"])
                t0 = time.time()
                model, hist, info = fit(model, tf, lf, Ttr, Tva, ytr, yva, out / "runs" / tag, epochs=cfg["epochs"], patience=cfg["patience"],
                                        lr=cfg["lr"], bs=cfg["batch_size"], device=dev, seed=seed, val_fn=ef, log=lambda s: print(f"[{tag}] {s}", flush=True))
                P = predict_full(model, Tte, dev); Pv = predict_full(model, Tva, dev)
                pf.parent.mkdir(parents=True, exist_ok=True)
                extra = {k: P[k] for k in ("w", "y_site", "logvar", "q_logit") if k in P}
                np.savez(pf, pred=P["mu"], y=dte["hr"], pid=dte["pid"], t0_ms=dte["t0_ms"], motion_power=dte["motion_power"], q_ext=qte, fft_err=ete,
                         val_pred=Pv["mu"], val_y=dva["hr"], **({"val_logvar": Pv["logvar"]} if "logvar" in Pv else {}), **extra)
                print(f"[{tag}] test {hr_metrics(dte['hr'], P['mu'])} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

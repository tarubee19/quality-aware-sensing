"""Single-site, early-fusion, late-fusion (mean and fixed inverse-val-MAE weights) baselines + heuristic FFT.
python -m experiments.run_baselines --config configs/baseline.yaml [--folds 0,1] [--backbones resnet]"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from src.data.dataset import SITES, load_set, save_json
from src.baselines.models import HRRegressor
from src.baselines.heuristics import fft_hr
from src.training.engine import fit, predict, get_device, env_info
from src.utils.metrics import hr_metrics
from experiments.common import load_cfg, make_splits, to_t, git_rev


def fwd(m, b): return m(b["x"])


def l1(o, y, b): return F.l1_loss(o, y)


def run_fold(cfg, fold, out, dev):
    cache = cfg["_data"]["cache_root"]; K = ["green_z", "hr", "t0_ms", "motion_power"]
    tr = load_set(cache, fold["train"], cfg["train_stride"], keys=K); va = load_set(cache, fold["val"], cfg["val_stride"], keys=K)
    te = load_set(cache, fold["test"], cfg["test_stride"], keys=K)
    ytr, yva = torch.from_numpy(tr["hr"]).float(), torch.from_numpy(va["hr"]).float()
    print(f"fold {fold['fold']}: train {len(ytr)} val {len(yva)} test {len(te['hr'])} windows", flush=True)
    for bb in cfg["backbones"]:
        hp = cfg["hp"][bb]
        variants = {f"single_{s}": [i] for i, s in enumerate(SITES)}; variants["early"] = list(range(4))
        preds = {}; valpreds = {}
        for name, ch in variants.items():
            tag = f"{bb}_{name}_fold{fold['fold']}"; pf = out / "predictions" / f"{tag}.npz"
            xs = lambda d: torch.from_numpy(d["green_z"][:, ch].astype(np.float32)).half()
            Xtr, Xva, Xte = xs(tr), xs(va), xs(te)
            if pf.exists():
                z = np.load(pf); preds[name], valpreds[name] = z["pred"], z["val_pred"]; continue
            model = HRRegressor(bb, len(ch)); t0 = time.time()
            model, hist, info = fit(model, fwd, l1, {"x": Xtr}, {"x": Xva}, ytr, yva, out / "runs" / tag, epochs=hp["epochs"],
                                    patience=hp["patience"], lr=hp["lr"], bs=hp["batch_size"], device=dev, seed=cfg["seed"],
                                    log=lambda s: print(f"[{tag}] {s}", flush=True))
            p = predict(model, fwd, {"x": Xte}, device=dev); pv = predict(model, fwd, {"x": Xva}, device=dev)
            pf.parent.mkdir(parents=True, exist_ok=True)
            np.savez(pf, pred=p, val_pred=pv, y=te["hr"], pid=te["pid"], t0_ms=te["t0_ms"], motion_power=te["motion_power"],
                     val_y=va["hr"])
            preds[name], valpreds[name] = p, pv
            print(f"[{tag}] test {hr_metrics(te['hr'], p)} ({time.time()-t0:.0f}s)", flush=True)
        # late fusion from single-site predictions
        P = np.stack([preds[f"single_{s}"] for s in SITES], 1); PV = np.stack([valpreds[f"single_{s}"] for s in SITES], 1)
        wv = 1.0 / np.array([np.mean(np.abs(PV[:, i] - va["hr"])) for i in range(4)]); wv /= wv.sum()
        for name, p in [("late_mean", P.mean(1)), ("late_fixedw", (P * wv).sum(1))]:
            np.savez(out / "predictions" / f"{bb}_{name}_fold{fold['fold']}.npz", pred=p, y=te["hr"], pid=te["pid"], t0_ms=te["t0_ms"],
                     motion_power=te["motion_power"], weights=wv)
    # heuristic FFT per site (no training)
    for i, s in enumerate(SITES):
        pf = out / "predictions" / f"fft_single_{s}_fold{fold['fold']}.npz"
        hr, pur = fft_hr(te["green_z"][:, i].astype(np.float32), cfg["_data"]["fs_model"])
        np.savez(pf, pred=hr, purity=pur, y=te["hr"], pid=te["pid"], t0_ms=te["t0_ms"], motion_power=te["motion_power"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--folds", default=None); ap.add_argument("--backbones", default=None); ap.add_argument("--dev", action="store_true")
    ap.add_argument("--participants", default=None); ap.add_argument("--n_folds", type=int, default=None); ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--train_stride", type=int, default=None); ap.add_argument("--out_dir", default=None); a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.backbones: cfg["backbones"] = a.backbones.split(",")
    if a.n_folds: cfg["n_folds"] = a.n_folds
    if a.epochs:
        for h in cfg["hp"].values(): h["epochs"] = a.epochs
    if a.train_stride: cfg["train_stride"] = a.train_stride
    if a.out_dir: cfg["out_dir"] = a.out_dir
    if a.dev: cfg.update(dev=True, epochs=2, patience=2, train_stride=16)
    out = Path(cfg["out_dir"]) if not (cfg["dev"] and not a.out_dir) else Path("results/dev/baselines"); out.mkdir(parents=True, exist_ok=True)
    folds, nw = make_splits(cfg, a.participants.split(",") if a.participants else None)
    save_json(dict(folds=folds, n_aligned_windows=nw, cfg={k: v for k, v in cfg.items() if k != "_data"}, env=env_info(), git=git_rev()),
              out / "splits_and_config.json")
    dev = get_device()
    for f in folds:
        if a.folds and str(f["fold"]) not in a.folds.split(","): continue
        run_fold(cfg, f, out, dev)


if __name__ == "__main__":
    main()

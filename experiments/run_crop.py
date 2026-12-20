"""Cropped-window input-length sensitivity (Earring single-site ResNet1D). NOT a re-windowed duration ablation:
the model is trained/evaluated on the LAST L seconds cropped from the same 8 s windows (same labels = HR of the full 8 s window), crop re-z-scored.
Same folds, strides, hyper-parameters as the ResNet baseline. python -m experiments.run_crop --len 4"""
import argparse, time, numpy as np, torch
from pathlib import Path
import torch.nn.functional as F
from src.data.dataset import load_set, SITES
from src.baselines.models import HRRegressor
from src.training.engine import fit, predict, get_device
from src.utils.metrics import hr_metrics
from experiments.common import load_cfg
import json

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--len", type=float, required=True); ap.add_argument("--site", default="Earring"); ap.add_argument("--folds", default="0,1,2,3,4"); a = ap.parse_args()
    cfg = load_cfg("configs/baseline.yaml"); dev = get_device(); fs = cfg["_data"]["fs_model"]; n = int(round(a.len * fs)); i = SITES.index(a.site)
    out = Path(f"results/ablation/crop_{a.len:g}s"); folds = json.load(open("results/baselines/splits_and_config.json"))["folds"]; hp = cfg["hp"]["resnet"]
    def prep(d):
        x = d["green_z"][:, i, -n:].astype(np.float32); x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
        return torch.from_numpy(x[:, None, :]).half()
    for f in folds:
        if str(f["fold"]) not in a.folds.split(","): continue
        tag = f"resnet_single_{a.site}_crop{a.len:g}s_fold{f['fold']}"; pf = out / "predictions" / f"{tag}.npz"
        if pf.exists(): continue
        K = ["green_z", "hr", "t0_ms", "motion_power"]; c = cfg["_data"]["cache_root"]
        tr = load_set(c, f["train"], cfg["train_stride"], keys=K); va = load_set(c, f["val"], cfg["val_stride"], keys=K); te = load_set(c, f["test"], cfg["test_stride"], keys=K)
        t0 = time.time(); model = HRRegressor("resnet", 1)
        model, hist, info = fit(model, lambda m, b: m(b["x"]), lambda o, y, b: F.l1_loss(o, y), {"x": prep(tr)}, {"x": prep(va)}, torch.from_numpy(tr["hr"]).float(), torch.from_numpy(va["hr"]).float(),
                                out / "runs" / tag, epochs=hp["epochs"], patience=hp["patience"], lr=hp["lr"], bs=hp["batch_size"], device=dev, seed=cfg["seed"], log=lambda s: print(f"[{tag}] {s}", flush=True))
        p = predict(model, lambda m, b: m(b["x"]), {"x": prep(te)}, device=dev); pf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pf, pred=p, y=te["hr"], pid=te["pid"], t0_ms=te["t0_ms"], motion_power=te["motion_power"]); print(f"[{tag}] test {hr_metrics(te['hr'], p)} ({time.time()-t0:.0f}s)", flush=True)
if __name__ == "__main__": main()

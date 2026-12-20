"""Additional-seed replicate of the Earring-only ResNet1D baseline. Identical to run_baselines (same folds, strides, inputs, hyper-parameters,
float16 z-scored 25 Hz green PPG); only the training seed differs. Output: results/seeds/earring_seed{S}/ (originals untouched).
python -m experiments.run_seed_earring --seed 1"""
import argparse, json, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from src.data.dataset import load_set, SITES
from src.baselines.models import HRRegressor
from src.training.engine import fit, predict, get_device
from src.utils.metrics import hr_metrics
from experiments.common import load_cfg

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--folds", default="0,1,2,3,4"); a = ap.parse_args()
    cfg = load_cfg("configs/baseline.yaml"); dev = get_device(); hp = cfg["hp"]["resnet"]; c = cfg["_data"]["cache_root"]; i = SITES.index("Earring")
    out = Path(f"results/seeds/earring_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    folds = json.load(open("results/baselines/splits_and_config.json"))["folds"]; json.dump(dict(seed=a.seed, cfg=cfg["hp"], folds=folds), open(out / "config.json", "w"), indent=1, default=str)
    xs = lambda d: torch.from_numpy(d["green_z"][:, [i]].astype(np.float32)).half(); K = ["green_z", "hr", "t0_ms", "motion_power"]
    for f in folds:
        if str(f["fold"]) not in a.folds.split(","): continue
        tag = f"resnet_single_Earring_fold{f['fold']}_seed{a.seed}"; pf = out / "predictions" / f"{tag}.npz"
        if pf.exists(): continue
        tr = load_set(c, f["train"], cfg["train_stride"], keys=K); va = load_set(c, f["val"], cfg["val_stride"], keys=K); te = load_set(c, f["test"], cfg["test_stride"], keys=K)
        t0 = time.time(); model = HRRegressor("resnet", 1)
        model, hist, info = fit(model, lambda m, b: m(b["x"]), lambda o, y, b: F.l1_loss(o, y), {"x": xs(tr)}, {"x": xs(va)}, torch.from_numpy(tr["hr"]).float(), torch.from_numpy(va["hr"]).float(),
                                out / "runs" / tag, epochs=hp["epochs"], patience=hp["patience"], lr=hp["lr"], bs=hp["batch_size"], device=dev, seed=a.seed, log=lambda s: print(f"[{tag}] {s}", flush=True))
        p = predict(model, lambda m, b: m(b["x"]), {"x": xs(te)}, device=dev); pf.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pf, pred=p, y=te["hr"], pid=te["pid"], t0_ms=te["t0_ms"], motion_power=te["motion_power"]); print(f"[{tag}] test {hr_metrics(te['hr'], p)} ({time.time()-t0:.0f}s)", flush=True)
if __name__ == "__main__": main()

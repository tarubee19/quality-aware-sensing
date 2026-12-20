"""Final experimental batch. Config: results/final_experiments/configs/final.yaml. Resumable (skips existing predictions; fit resumes last.pt).
python -m experiments.run_final --exp A|B|C [--seeds 1,2] [--folds 0,1] [--smoke]
A: DeepConvLSTM earring-only; B: gate_emb fusion with DeepConvLSTM encoders; C: ResNet gate_emb without auxiliary quality loss."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from src.data.dataset import load_set, SITES
from src.baselines.models import HRRegressor, DeepConvLSTMEncoder, ResNet1DEncoder
from src.fusion.model import AdaptiveFusion
from src.training.engine import fit, predict, get_device, env_info
from src.utils.metrics import hr_metrics
from experiments.common import load_cfg, git_rev
from experiments.run_quality import get_feats
from experiments.run_fusion import build_inputs, make_fns, predict_full, KEYS

NAMES = {"A": "A_dcl_earring", "B": "B_dcl_fusion", "C": "C_gate_emb_noaux"}
ROOT = Path("results/final_experiments")

def build_model(exp):
    if exp == "A": return HRRegressor("dcl", 1)
    if exp == "C": return AdaptiveFusion(4, gate="emb", fuse="emb", uncertainty="none")
    m = AdaptiveFusion(4, d=128, gate="emb", fuse="emb", uncertainty="none")
    m.enc = nn.ModuleList([DeepConvLSTMEncoder(1) for _ in range(4)])   # out_dim 128, same encoder class as the single-site DCL
    return m

def settings(exp):
    bcfg, fcfg = load_cfg("configs/baseline.yaml"), load_cfg("configs/fusion.yaml"); hp = bcfg["hp"]["dcl"]
    if exp == "A": return fcfg, dict(epochs=hp["epochs"], patience=hp["patience"], lr=hp["lr"], bs=hp["batch_size"]), None, 0.0
    loss = dict(fcfg["loss"])
    if exp == "B": tr = dict(epochs=hp["epochs"], patience=hp["patience"], lr=hp["lr"], bs=hp["batch_size"])
    else: tr = dict(epochs=fcfg["epochs"], patience=fcfg["patience"], lr=fcfg["lr"], bs=fcfg["batch_size"]); loss["a_q"] = 0.0
    return fcfg, tr, loss, fcfg["site_dropout"]

def data_for(exp, cfg, fold):
    c = cfg["_data"]["cache_root"]; parts = [("train", "train_stride"), ("val", "val_stride"), ("test", "test_stride")]
    out = []
    for k, s in parts:
        if exp == "A":
            d = load_set(c, fold[k], cfg[s], keys=["green_z", "hr", "t0_ms", "motion_power"])
            T = {"x": torch.from_numpy(d["green_z"][:, [SITES.index("Earring")]].astype(np.float32)).half()}
        elif exp == "B":     # as existing fusion: quality labels feed the auxiliary loss only
            Ft = get_feats(cfg, fold[k], cfg[s], Path("data/features"))
            T, d, _ = build_inputs(cfg, fold[k], cfg[s], Ft["F"], np.zeros(Ft["F"].shape[:2], np.float32))
        else:                # C: no quality label or score is ever loaded
            d = load_set(c, fold[k], cfg[s], keys=KEYS); N = len(d["hr"])
            T = dict(x=torch.from_numpy(d["green_z"]), acc=torch.from_numpy(d["acc"]), q=torch.zeros(N, 4),
                     mp=torch.from_numpy(np.log10(d["motion_power"] + 1e-6).astype(np.float32)), mask=torch.ones(N, 4), qlab=torch.zeros(N, 4))
        out.append((T, d))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True, choices=list(NAMES)); ap.add_argument("--seeds"); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    cfg, tr, loss, drop = settings(a.exp); dev = get_device(); name = NAMES[a.exp]
    import yaml; final = yaml.safe_load(open(ROOT / "configs/final.yaml"))
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else final[f"seeds_{a.exp}"]
    folds = json.load(open("results/baselines/splits_and_config.json"))["folds"]
    for f in folds:
        if str(f["fold"]) not in a.folds.split(","): continue
        todo = [s for s in seeds if a.smoke or not (ROOT / name / f"seed{s}" / "predictions" / f"{name}_fold{f['fold']}_seed{s}.npz").exists()]
        if not todo: continue
        (Ttr, dtr), (Tva, dva), (Tte, dte) = data_for(a.exp, cfg, f)
        ytr, yva = torch.from_numpy(dtr["hr"]).float(), torch.from_numpy(dva["hr"]).float()
        for seed in todo:
            out = (ROOT / "smoke" if a.smoke else ROOT) / name / f"seed{seed}"; tag = f"{name}_fold{f['fold']}_seed{seed}"
            (out / "predictions").mkdir(parents=True, exist_ok=True)
            json.dump(dict(exp=name, seed=seed, training=tr, loss=loss, site_dropout=drop, train_stride=cfg["train_stride"], val_stride=cfg["val_stride"], test_stride=cfg["test_stride"],
                           folds=folds, env=env_info(), git=git_rev()), open(out / "config.json", "w"), indent=1, default=str)
            torch.manual_seed(seed); model = build_model(a.exp); ep = dict(tr, epochs=2) if a.smoke else tr
            if a.exp == "A": fwd = lambda m, b: m(b["x"]); ef = None; lf = lambda o, y, b: F.l1_loss(o, y)
            else: fwd, ef, lf = make_fns(loss, "none", drop)
            t0 = time.time(); torch.cuda.reset_peak_memory_stats()
            model, hist, info = fit(model, fwd, lf, Ttr, Tva, ytr, yva, out / "runs" / tag, epochs=ep["epochs"], patience=ep["patience"], lr=ep["lr"], bs=ep["bs"],
                                    device=dev, seed=seed, val_fn=ef, log=lambda s: print(f"[{tag}] {s}", flush=True))
            if a.exp == "A":
                p = predict(model, fwd, Tte, device=dev); p = p[:, 0] if p.ndim > 1 else p; pv = predict(model, fwd, Tva, device=dev); pv = pv[:, 0] if pv.ndim > 1 else pv; extra = {}
            else:
                P = predict_full(model, Tte, dev); p, pv = P["mu"], predict_full(model, Tva, dev)["mu"]; extra = dict(w=P["w"], y_site=P["y_site"])
            np.savez(out / "predictions" / f"{tag}.npz", pred=p, y=dte["hr"], pid=dte["pid"], t0_ms=dte["t0_ms"], motion_power=dte["motion_power"], val_pred=pv, val_y=dva["hr"], **extra)
            print(f"[{tag}] test {hr_metrics(dte['hr'], p)} wall {time.time()-t0:.0f}s peakGB {info['peak_gpu_mem_gb']:.2f}", flush=True)

if __name__ == "__main__":
    main()

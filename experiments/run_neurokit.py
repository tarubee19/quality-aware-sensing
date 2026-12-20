"""NeuroKit2 (Elgendi PPG peaks) baseline on RAW 100 Hz windows, evaluated on test windows with stride (test_stride*subsample).
Compared against FFT/ResNet single-site predictions on exactly the same windows (matched on pid,t0_ms).
python -m experiments.run_neurokit --config configs/baseline.yaml --subsample 5"""
import argparse, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from src.data.dataset import SITES, align_sites, pid_num
from src.baselines.heuristics import neurokit_hr
from experiments.common import load_cfg
from src.utils.metrics import hr_metrics


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/baseline.yaml"); ap.add_argument("--subsample", type=int, default=5)
    ap.add_argument("--folds", default=None); a = ap.parse_args(); cfg = load_cfg(a.config)
    split = __import__("json").load(open(Path(cfg["out_dir"]) / "splits_and_config.json"))["folds"]; out = Path("results/neurokit/predictions"); out.mkdir(parents=True, exist_ok=True)
    cache, raw = Path(cfg["_data"]["cache_root"]), Path(cfg["_data"]["raw_root"])
    for f in split:
        if a.folds and str(f["fold"]) not in a.folds.split(","): continue
        res = {s: dict(pred=[], y=[], pid=[], t0=[]) for s in SITES}
        for p in f["test"]:
            t0s = {s: np.load(cache / f"{p}_{s}.npz")["t0_ms"] for s in SITES}; idx = align_sites(t0s, cfg["_data"]["align_tolerance_ms"])
            sel = np.arange(0, len(idx[SITES[0]]), cfg["test_stride"] * a.subsample)
            for s in SITES:
                z = np.load(raw / p / f"alignment_windows_{p}_{s}.npz"); ii = idx[s][sel]; assert np.array_equal(z["t0_ms"][ii], t0s[s][ii])
                g = z["ppg_green"][ii]
                res[s]["pred"] += [neurokit_hr(w, 100) for w in g]; res[s]["y"] += list(np.load(cache / f"{p}_{SITES[0]}.npz")["hr"][idx[SITES[0]][sel]])
                res[s]["pid"] += [p] * len(ii); res[s]["t0"] += list(t0s[SITES[0]][idx[SITES[0]][sel]])
        for s in SITES:
            d = {k: np.array(v) for k, v in res[s].items()}
            np.savez(out / f"nk_single_{s}_fold{f['fold']}.npz", pred=d["pred"], y=d["y"], pid=d["pid"], t0_ms=d["t0"])
            ok = np.isfinite(d["pred"]); print(f"fold{f['fold']} {s}: valid {ok.mean():.3f}", hr_metrics(d["y"][ok], d["pred"][ok]), flush=True)


if __name__ == "__main__":
    main()

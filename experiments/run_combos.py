"""Sensor-combination ablation: evaluate trained fusion checkpoints with subsets of sites made unavailable at test time (masked gate => weight 0).
Models were trained with random site dropout, so missing streams are in-distribution. Uses saved checkpoints + saved external quality scores.
python -m experiments.run_combos --variants proposed,fixed_uniform,gate_emb"""
import argparse, itertools, json, yaml
from pathlib import Path
import numpy as np, pandas as pd, torch
from src.data.dataset import SITES, load_set
from src.fusion.model import AdaptiveFusion
from src.training.engine import get_device
from src.utils.stats import participant_stats, metrics_from_sums, make_resamples, bootstrap_metric, ci
from experiments.common import load_cfg
from experiments.run_fusion import predict_full


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/fusion.yaml"); ap.add_argument("--variants", default="proposed,fixed_uniform,gate_emb")
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); cfg = load_cfg(a.config); root = Path(cfg["out_dir"]); dev = get_device()
    folds = json.load(open(root / "splits_and_config.json"))["folds"]; combos = [c for r in range(1, 5) for c in itertools.combinations(range(4), r)]
    store = {(v, c): [] for v in a.variants.split(",") for c in combos}; ys, pids = [], []
    for f in folds:
        d = load_set(cfg["_data"]["cache_root"], f["test"], cfg["test_stride"], keys=["green_z", "acc", "motion_power", "hr", "t0_ms"])
        for v in a.variants.split(","):
            pf = root / "predictions" / f"{v}_fold{f['fold']}_seed{a.seed}.npz"
            if not pf.exists(): continue
            z = np.load(pf); assert np.array_equal(z["t0_ms"], d["t0_ms"]) and np.array_equal(z["pid"], d["pid"])
            T = dict(x=torch.from_numpy(d["green_z"]), acc=torch.from_numpy(d["acc"]), q=torch.from_numpy(z["q_ext"]), mp=torch.from_numpy(np.log10(d["motion_power"] + 1e-6).astype(np.float32)),
                     mask=torch.ones(len(d["hr"]), 4), qlab=torch.zeros(len(d["hr"]), 4))
            vc = cfg["variants"][v]; m = AdaptiveFusion(4, gate=vc["gate"], fuse=vc["fuse"], uncertainty=vc["uncertainty"]).to(dev)
            m.load_state_dict(torch.load(root / "runs" / f"{v}_fold{f['fold']}_seed{a.seed}" / "best.pt", map_location=dev))
            for c in combos:
                mask = np.zeros((1, 4), np.float32); mask[0, list(c)] = 1; store[(v, c)].append(predict_full(m, T, dev, mask=mask)["mu"])
        ys.append((d["hr"], d["pid"]))
    y = np.concatenate([a_[0] for a_ in ys]); pid = np.concatenate([a_[1] for a_ in ys]); order = np.unique(pid); idx = make_resamples(len(order), 1000); rows = []
    for (v, c), ps in store.items():
        if not ps: continue
        p = np.concatenate(ps); M = participant_stats(y, p, pid, order); lo, hi = ci(bootstrap_metric(M, idx)); mm = metrics_from_sums(M.sum(0))
        rows.append(dict(variant=v, sites="+".join(SITES[i] for i in c), n_sites=len(c), mae=float(mm["mae"]), ci_lo=lo, ci_hi=hi, rmse=float(mm["rmse"]), r=float(mm["r"])))
    T_ = pd.DataFrame(rows); T_.to_csv("results/tables/site_combinations.csv", index=False); print(T_.pivot(index="sites", columns="variant", values="mae").round(3).to_string())


if __name__ == "__main__":
    main()

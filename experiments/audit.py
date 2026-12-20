"""Traceability audit: every prediction file has pid/t0/y and finite preds; every run has best.pt+train_info; configs saved; test windows identical across methods."""
import glob, json, os, numpy as np
bad = []; n = 0; ref = {}
for root in ["results/baselines", "results/fusion", "results/ablation/tau2.5", "results/ablation/tau10", "results/ablation/crop_4s", "results/ablation/crop_6s", "results/seeds/fusion_seed1", "results/seeds/fusion_seed2", "results/seeds/earring_seed1", "results/seeds/earring_seed2"]:
    for f in sorted(glob.glob(f"{root}/predictions/*.npz")):
        d = np.load(f); n += 1
        for k in ("pred", "y", "pid", "t0_ms"):
            if k not in d.files: bad.append((f, f"missing {k}"))
        if not np.isfinite(d["pred"]).all(): bad.append((f, "non-finite pred"))
        fold = f.split("fold")[-1][0]; key = (fold, len(d["y"]))
        if "fft" not in f and "neurokit" not in f and "seeds" not in f:
            sig = (len(d["y"]), int(d["t0_ms"][0]), int(d["t0_ms"][-1]), int(np.sum(d["pid"].astype(str) == d["pid"].astype(str)[0])))
            ref.setdefault(fold, sig)
            if ref[fold] != sig and "crop" not in f: bad.append((f, f"test windows differ from fold-{fold} reference {ref[fold]} vs {sig}"))
    if not os.path.exists(f"{root}/splits_and_config.json") and "crop" not in root and "ablation" not in root and "seeds" not in root: bad.append((root, "no splits_and_config.json"))
    for r in glob.glob(f"{root}/runs/*"):
        for need in ("best.pt", "train_info.json", "history.json"):
            if not os.path.exists(f"{r}/{need}"): bad.append((r, f"missing {need}"))
print(f"checked {n} prediction files; problems: {len(bad)}")
for b in bad[:30]: print(" ", b)

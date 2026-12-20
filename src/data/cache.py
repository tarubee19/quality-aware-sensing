"""Build compact per-(participant, site) caches from the released 8 s windowed files.

Per window we store (all derived from inputs available at inference time, no ECG):
  green_z, ir_z : per-window z-scored PPG resampled 100->25 Hz (float16, N x 200)
  g_mean, g_std, ir_mean, ir_std : raw DC level / AC spread of the window (for quality features)
  acc           : mean-removed 3-axis accel at 25 Hz (float16, N x 3 x 200)
  motion_power  : mean squared magnitude of mean-removed accel at 100 Hz (g^2 units; unit assumed, see docs)
  acc_mean_mag  : mean |a| (static component, orientation information)
Labels / metadata: hr_gt (ECG-derived reference; training/eval target only), n_peaks, t0_ms.
ECG waveforms are NOT cached (only the ECG-derived hr_gt and n_peaks are kept as references).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import yaml
from scipy.signal import resample_poly


def load_cfg(path="configs/data.yaml"):
    return yaml.safe_load(open(path))


def zscore(x, eps=1e-8):
    m = x.mean(-1, keepdims=True); s = x.std(-1, keepdims=True)
    return (x - m) / (s + eps), m[..., 0], s[..., 0]


def build_one(src: Path, fs_in=100, fs_model=25, hr_range=(30, 210)):
    z = np.load(src, allow_pickle=False)
    n0 = len(z["hr_gt"])
    hr = z["hr_gt"].astype(np.float32)
    g = z["ppg_green"].astype(np.float64); ir = z["ppg_ir"].astype(np.float64)
    a = np.stack([z["accel_x"], z["accel_y"], z["accel_z"]], 1).astype(np.float64)  # N,3,T
    finite = np.isfinite(g).all(1) & np.isfinite(ir).all(1) & np.isfinite(a).all((1, 2)) & np.isfinite(hr)
    inrange = (hr >= hr_range[0]) & (hr <= hr_range[1])
    flat = (g.std(1) > 0)
    keep = finite & inrange & flat
    stats = dict(n_windows_file=int(n0), n_nonfinite=int((~finite).sum()), n_hr_out_of_range=int((finite & ~inrange).sum()),
                 n_flat=int((finite & inrange & ~flat).sum()), n_kept=int(keep.sum()))
    idx = np.where(keep)[0]
    up, down = 1, fs_in // fs_model
    out = {}
    CH = 20000  # chunk to bound memory
    gz, irz, acc, gm, gs, im, is_, mp, am = ([] for _ in range(9))
    for i in range(0, len(idx), CH):
        j = idx[i:i + CH]
        # remove the per-window mean BEFORE polyphase resampling: resample_poly zero-pads, and the large PPG DC offset
        # (~1e4 ADC counts) would otherwise create edge transients (bug found & fixed in dev, see tests)
        gg = resample_poly(g[j] - g[j].mean(1, keepdims=True), up, down, axis=1)
        ii = resample_poly(ir[j] - ir[j].mean(1, keepdims=True), up, down, axis=1)
        z1, m1, s1 = zscore(gg); z2, m2, s2 = zscore(ii)
        gz.append(z1.astype(np.float16)); irz.append(z2.astype(np.float16))
        gm.append(g[j].mean(1)); gs.append(g[j].std(1)); im.append(ir[j].mean(1)); is_.append(ir[j].std(1))
        aa = a[j]; dyn = aa - aa.mean(2, keepdims=True)
        mp.append((dyn ** 2).sum(1).mean(1)); am.append(np.sqrt((aa ** 2).sum(1)).mean(1))
        acc.append(resample_poly(dyn, up, down, axis=2).astype(np.float16))
    out = dict(green_z=np.concatenate(gz), ir_z=np.concatenate(irz), acc=np.concatenate(acc),
               g_mean=np.concatenate(gm).astype(np.float32), g_std=np.concatenate(gs).astype(np.float32),
               ir_mean=np.concatenate(im).astype(np.float32), ir_std=np.concatenate(is_).astype(np.float32),
               motion_power=np.concatenate(mp).astype(np.float32), acc_mean_mag=np.concatenate(am).astype(np.float32),
               hr=hr[idx], n_peaks=z["n_peaks"][idx].astype(np.int16), t0_ms=z["t0_ms"][idx].astype(np.int64))
    return out, stats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--participants", default=None, help="comma list, default all found"); a = ap.parse_args()
    cfg = load_cfg(a.config); raw = Path(cfg["raw_root"]); cache = Path(cfg["cache_root"]); cache.mkdir(parents=True, exist_ok=True)
    pids = sorted([p.name for p in raw.iterdir() if p.is_dir()], key=lambda s: int(s[1:]))
    if a.participants: pids = [p for p in pids if p in a.participants.split(",")]
    mpath = cache / "build_stats.json"
    allstats = json.load(open(mpath)) if mpath.exists() else {}
    for pid in pids:
        for site in cfg["sites"]:
            dst = cache / f"{pid}_{site}.npz"; src = raw / pid / f"alignment_windows_{pid}_{site}.npz"
            if dst.exists() or not src.exists():
                continue
            t = time.time()
            try:
                out, st = build_one(src, cfg["fs_in"], cfg["fs_model"], tuple(cfg["hr_valid_range"]))
            except Exception as e:  # incomplete download etc.
                print(f"SKIP {pid} {site}: {type(e).__name__}: {e}"); continue
            np.savez(str(dst) + ".tmp.npz", **out); Path(str(dst) + ".tmp.npz").replace(dst)
            allstats[f"{pid}_{site}"] = st; json.dump(allstats, open(mpath, "w"), indent=1)
            print(f"{pid} {site}: {st} ({time.time()-t:.1f}s)", flush=True)

if __name__ == "__main__":
    main()

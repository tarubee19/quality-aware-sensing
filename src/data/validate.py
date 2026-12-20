"""Dataset validation: manifest, per-participant/site statistics, synchronisation residuals, figures.
Run: python -m src.data.validate   (rerunnable; reads only data/cache and the original windowed files for ppg_fs checks)"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.dataset import SITES, pid_num, align_sites, load_aligned
from src.data.cache import load_cfg


def main(cfg_path="configs/data.yaml", out="results/tables"):
    cfg = load_cfg(cfg_path); cache = Path(cfg["cache_root"]); raw = Path(cfg["raw_root"]); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("results/figures"); fig_dir.mkdir(parents=True, exist_ok=True)
    bs = json.load(open(cache / "build_stats.json"))
    pids = sorted({k.split("_")[0] for k in bs}, key=pid_num); rows, srows, hrs = [], [], {s: [] for s in SITES}
    for p in pids:
        t0s = {}
        for s in SITES:
            f = cache / f"{p}_{s}.npz"
            if not f.exists(): rows.append(dict(pid=p, site=s, available=False)); continue
            z = np.load(f); t0 = z["t0_ms"]; t0s[s] = t0; st = bs[f"{p}_{s}"]
            d = np.diff(t0); gaps = d > 1500
            cover = float(np.sum(np.minimum(np.diff(np.r_[t0, t0[-1] + 8000]), 8000)) / 3.6e6)  # union-ish coverage in hours
            rows.append(dict(pid=p, site=s, available=True, n_windows_file=st["n_windows_file"], n_kept=st["n_kept"],
                             n_excl_nonfinite=st["n_nonfinite"], n_excl_hr_range=st["n_hr_out_of_range"], n_excl_flat=st["n_flat"],
                             hours_covered=cover, n_segments=int(gaps.sum() + 1), median_stride_ms=float(np.median(d)),
                             hr_mean=float(z["hr"].mean()), hr_std=float(z["hr"].std()), hr_min=float(z["hr"].min()), hr_max=float(z["hr"].max()),
                             motion_p50=float(np.median(z["motion_power"])), motion_p99=float(np.percentile(z["motion_power"], 99)),
                             g_mean=float(z["g_mean"].mean()), g_std_med=float(np.median(z["g_std"]))))
            hrs[s].append(z["hr"][::5])
        if len(t0s) == 4:
            idx = align_sites(t0s, cfg["align_tolerance_ms"]); ref = min(t0s, key=lambda s: len(t0s[s]))
            res = {s: np.abs(t0s[s][idx[s]] - t0s[ref][idx[ref]]) for s in SITES}
            n = len(idx[ref]); srows.append(dict(pid=p, n_aligned=n, aligned_hours=n / 3600, frac_of_min_site=n / min(len(v) for v in t0s.values()),
                                                  max_offset_ms=float(max(r.max() for r in res.values())) if n else np.nan,
                                                  median_offset_ms=float(np.median(np.concatenate(list(res.values())))) if n else np.nan))
    df = pd.DataFrame(rows); sd = pd.DataFrame(srows)
    df.to_csv(out / "dataset_site_stats.csv", index=False); sd.to_csv(out / "dataset_sync_stats.csv", index=False)
    man = dict(n_participants=len(pids), participants=pids, per_site_windows={s: int(df[df.site == s].n_kept.sum()) for s in SITES},
               per_site_windows_in_file={s: int(df[df.site == s].n_windows_file.sum()) for s in SITES},
               per_site_hours_covered={s: float(df[df.site == s].hours_covered.sum()) for s in SITES},
               aligned_windows_total=int(sd.n_aligned.sum()), aligned_hours=float(sd.aligned_hours.sum()),
               participants_with_all_4_sites=int(len(sd)), excluded_total={k: int(df[k].sum()) for k in
               ["n_excl_nonfinite", "n_excl_hr_range", "n_excl_flat"]}, window_s=cfg["window_s"], fs_in=cfg["fs_in"])
    json.dump(man, open(out / "dataset_manifest.json", "w"), indent=1)
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    pv = df.pivot(index="pid", columns="site", values="hours_covered").reindex(pids); pv.plot.bar(ax=ax[0]); ax[0].set_ylabel("hours of 8 s-window coverage"); ax[0].set_xlabel("participant"); ax[0].set_title("Recording coverage per participant and site")
    for s in SITES: ax[1].hist(np.concatenate(hrs[s]), bins=60, alpha=0.5, label=s, density=True)
    ax[1].set_xlabel("ECG-derived HR (bpm)"); ax[1].legend(); ax[1].set_ylabel("density"); ax[1].set_title("Reference heart-rate distribution")
    plt.tight_layout(); plt.savefig(fig_dir / "dataset_overview.png", dpi=130); plt.close()
    d = load_aligned(cache, pids[0], keys=["green_z", "acc", "hr"]); i = len(d["hr"]) // 2; t = np.arange(200) / 25
    fig, ax = plt.subplots(5, 1, figsize=(9, 8), sharex=True)
    for k, s in enumerate(SITES): ax[k].plot(t, d["green_z"][i, k].astype(float)); ax[k].set_ylabel(f"{s}\n(z-score)", fontsize=8)
    ax[4].plot(t, np.linalg.norm(d["acc"][i, 1].astype(float), axis=0)); ax[4].set_ylabel("Ring |accel|\n(native units)", fontsize=8)
    ax[0].set_title(f"{pids[0]}: synchronized 8 s window, reference HR {d['hr'][i]:.1f} bpm"); ax[4].set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(fig_dir / "example_synchronized_window.png", dpi=130); plt.close()
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()

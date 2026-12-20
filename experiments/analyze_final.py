"""Analysis of the final batch from saved predictions only. Comparisons are pre-specified in results/final_experiments/configs/final.yaml.
python -m experiments.analyze_final   -> results/final_experiments/summaries/*.csv, plots/*.png
Participant = resampling unit everywhere. 'seed-averaged' = metric computed per seed, then averaged (not an ensemble)."""
import json, os, numpy as np, pandas as pd, yaml
from pathlib import Path
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("results/final_experiments"); S = R / "summaries"; P = R / "plots"; S.mkdir(exist_ok=True); P.mkdir(exist_ok=True)
SEEDS = [0, 1, 2]; NB = 10000

def path(model, s, k):
    if model in ("resnet_earring", "A_dcl_earring"):
        bb = "resnet" if model == "resnet_earring" else "dcl"
        if s == 0: return f"results/baselines/predictions/{bb}_single_Earring_fold{k}.npz", f"results/baselines/runs/{bb}_single_Earring_fold{k}"
        if model == "resnet_earring": d = f"results/seeds/earring_seed{s}"; t = f"resnet_single_Earring_fold{k}_seed{s}"
        else: d = f"{R}/A_dcl_earring/seed{s}"; t = f"A_dcl_earring_fold{k}_seed{s}"
    elif model in ("gate_emb", "proposed"):
        d = "results/fusion" if s == 0 else f"results/seeds/fusion_seed{s}"; t = f"{model}_fold{k}_seed{s}"
    else: d = f"{R}/{model}/seed{s}"; t = f"{model}_fold{k}_seed{s}"
    return f"{d}/predictions/{t}.npz", f"{d}/runs/{t}"

MODELS = {"resnet_earring": ("ResNet1D", "Earring", "existing"), "A_dcl_earring": ("DeepConvLSTM", "Earring", "seed 0 existing; 1,2 new"),
          "gate_emb": ("ResNet1D encoders, embedding gate", "4 sites", "existing"), "proposed": ("ResNet1D encoders, emb+quality+motion gate", "4 sites + accel", "existing"),
          "B_dcl_fusion": ("DeepConvLSTM encoders, embedding gate", "4 sites", "new"), "C_gate_emb_noaux": ("ResNet1D encoders, embedding gate, no quality loss", "4 sites", "new")}
m = lambda e: (float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())))
D, runs, inv, missing = {}, [], [], []
for model in MODELS:
    for s in SEEDS:
        parts = []
        for k in range(5):
            f, run = path(model, s, k); ok = os.path.exists(f)
            ti = json.load(open(f"{run}/train_info.json")) if os.path.exists(f"{run}/train_info.json") else {}
            inv.append(dict(model=model, seed=s, fold=k, status="done" if ok else "MISSING", prediction=f, checkpoint=f"{run}/best.pt", checkpoint_exists=os.path.exists(f"{run}/best.pt"),
                            epochs_run=ti.get("epochs_run"), best_val_mae=ti.get("best_val_mae"), train_seconds=ti.get("train_seconds"), peak_gpu_gb=ti.get("peak_gpu_mem_gb")))
            if not ok: missing.append((model, s, k)); continue
            z = np.load(f); d = pd.DataFrame(dict(pid=z["pid"], t0=z["t0_ms"], y=z["y"], p=z["pred"])); d["fold"] = k; parts.append(d)
            mae, rmse = m(d.p - d.y); runs.append(dict(model=model, seed=s, fold=k, n=len(d), n_participants=d.pid.nunique(), mae=mae, rmse=rmse, r=float(np.corrcoef(d.p, d.y)[0, 1])))
        if len(parts) == 5:
            d = pd.concat(parts, ignore_index=True); D[(model, s)] = d; mae, rmse = m(d.p - d.y)
            runs.append(dict(model=model, seed=s, fold="all", n=len(d), n_participants=d.pid.nunique(), mae=mae, rmse=rmse, r=float(np.corrcoef(d.p, d.y)[0, 1])))
pd.DataFrame(inv).to_csv(S / "config_inventory.csv", index=False); pd.DataFrame(runs).to_csv(S / "run_level_metrics.csv", index=False)
print("missing runs:", len(missing))
ready = [mm for mm in MODELS if all((mm, s) in D for s in SEEDS)]
ref = D[("resnet_earring", 0)]; pids = np.array(sorted(ref.pid.unique())); N = len(pids)
for k, d in D.items():
    assert len(d) == len(ref) and np.array_equal(d.pid.values, ref.pid.values) and np.array_equal(d.t0.values, ref.t0.values) and np.allclose(d.y, ref.y), f"test set differs: {k}"
    assert not d.duplicated(["pid", "t0"]).any() and np.isfinite(d.p).all(), k
code = pd.Categorical(ref.pid, categories=pids).codes; nw = np.bincount(code, minlength=N)
PA, SA, SS, pr = {}, {}, {}, []                     # per-participant MAE / abs-error sum / squared-error sum
for mm in ready:
    for s in SEEDS:
        e = (D[(mm, s)].p - D[(mm, s)].y).values
        a = np.bincount(code, np.abs(e), N); q = np.bincount(code, e ** 2, N); SA[(mm, s)], SS[(mm, s)], PA[(mm, s)] = a, q, a / nw
        pr += [dict(model=mm, seed=s, pid=p, n=int(nw[i]), mae=a[i] / nw[i], rmse=np.sqrt(q[i] / nw[i])) for i, p in enumerate(pids)]
pd.DataFrame(pr).to_csv(S / "participant_metrics.csv", index=False)
idx = np.random.default_rng(0).integers(0, N, (NB, N))
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
pooled = lambda sums: sums[idx].sum(1) / nw[idx].sum(1)
rows = []
for mm in ready:
    maes = [m(D[(mm, s)].p - D[(mm, s)].y) for s in SEEDS]; a = np.mean([SA[(mm, s)] for s in SEEDS], 0); pm = np.mean([PA[(mm, s)] for s in SEEDS], 0)
    ens = np.mean([D[(mm, s)].p.values for s in SEEDS], 0) - ref.y.values; ae = [np.abs(D[(mm, s)].p - D[(mm, s)].y) for s in SEEDS]
    lo, hi = ci(pooled(a)); plo, phi = ci(pm[idx].mean(1))
    rows.append(dict(model=mm, architecture=MODELS[mm][0], input=MODELS[mm][1], seeds="0,1,2", source=MODELS[mm][2],
                     mae_seed0=maes[0][0], mae_seed1=maes[1][0], mae_seed2=maes[2][0], mae=np.mean([x[0] for x in maes]), mae_seed_sd=np.std([x[0] for x in maes], ddof=1), mae_ci_lo=lo, mae_ci_hi=hi,
                     rmse=np.mean([x[1] for x in maes]), r=np.mean([np.corrcoef(D[(mm, s)].p, D[(mm, s)].y)[0, 1] for s in SEEDS]),
                     participant_mean_mae=pm.mean(), participant_ci_lo=plo, participant_ci_hi=phi,
                     p90=np.mean([np.percentile(x, 90) for x in ae]), p95=np.mean([np.percentile(x, 95) for x in ae]), p99=np.mean([np.percentile(x, 99) for x in ae]),
                     ensemble3_mae_not_a_single_model=m(ens)[0]))
T = pd.DataFrame(rows); T.to_csv(S / "model_summary.csv", index=False); print(T[["model", "mae_seed0", "mae_seed1", "mae_seed2", "mae", "mae_ci_lo", "mae_ci_hi", "rmse"]].round(3).to_string(index=False))
cfg = yaml.safe_load(open(R / "configs/final.yaml")); out = []; fold_of = ref.groupby("pid").fold.first().reindex(pids).values
for kind, pairs in (("primary", cfg["primary_comparisons"]), ("secondary", cfg["secondary_comparisons"])):
    for A, B in pairs:
        if A not in ready or B not in ready: continue
        def add(scope, pa, pb, sa, sb):
            d = pa - pb; lo, hi = ci(d[idx].mean(1)); plo, phi = ci(pooled(sa - sb)); frac = (d[idx] < 0).mean(1)
            out.append(dict(kind=kind, A=A, B=B, scope=scope, mean_participant_diff_A_minus_B=d.mean(), ci_lo=lo, ci_hi=hi, median_diff=np.median(d), pooled_window_mae_diff=(sa - sb).sum() / nw.sum(),
                            pooled_ci_lo=plo, pooled_ci_hi=phi, n_A_better=int((d < 0).sum()), n=N, frac_A_better=(d < 0).mean(), frac_ci_lo=ci(frac)[0], frac_ci_hi=ci(frac)[1],
                            largest_gain=-d.min(), largest_loss=d.max(), wilcoxon_p=float(wilcoxon(d).pvalue)))
        add("seed-averaged", *(np.mean([X[(mm, s)] for s in SEEDS], 0) for X, mm in ((PA, A), (PA, B), (SA, A), (SA, B))))
        for s in SEEDS: add(f"seed {s}", PA[(A, s)], PA[(B, s)], SA[(A, s)], SA[(B, s)])
C = pd.DataFrame(out); C.to_csv(S / "paired_comparisons.csv", index=False)
if len(C): print(C[C.scope == "seed-averaged"][["kind", "A", "B", "mean_participant_diff_A_minus_B", "ci_lo", "ci_hi", "n_A_better", "pooled_window_mae_diff"]].round(3).to_string(index=False))
fr = []
for A, B in cfg["primary_comparisons"] + cfg["secondary_comparisons"]:
    if A in ready and B in ready:
        for k in range(5):
            sel = fold_of == k
            a = sum(SA[(A, s)][sel].sum() for s in SEEDS) / 3 / nw[sel].sum(); b = sum(SA[(B, s)][sel].sum() for s in SEEDS) / 3 / nw[sel].sum()
            fr.append(dict(A=A, B=B, fold=k, n_test_participants=int(sel.sum()), n_windows=int(nw[sel].sum()), mae_A=a, mae_B=b, diff=a - b))
pd.DataFrame(fr).to_csv(S / "per_fold_comparisons.csv", index=False)
if len(T):
    t = T.sort_values("mae"); fig, ax = plt.subplots(figsize=(9, 4.5)); y = np.arange(len(t))
    ax.errorbar(t.mae, y, xerr=[t.mae - t.mae_ci_lo, t.mae_ci_hi - t.mae], fmt="o", capsize=3, label="3-seed mean, 95% participant CI")
    for j, s in enumerate(SEEDS): ax.scatter(t[f"mae_seed{s}"], y + 0.25, s=14, marker="x", color="k", label="individual seeds" if j == 0 else None)
    ax.set_yticks(y); ax.set_yticklabels(t.model); ax.set_xlabel("pooled test MAE (bpm)"); ax.legend(); plt.tight_layout(); plt.savefig(P / "mae_by_model.png", dpi=140); plt.close()
prim = [(A, B) for A, B in cfg["primary_comparisons"] if A in ready and B in ready]
if prim:
    fig, axs = plt.subplots(1, len(prim), figsize=(6 * len(prim), 4), squeeze=False)
    for ax, (A, B) in zip(axs[0], prim):
        d = np.sort(np.mean([PA[(A, s)] - PA[(B, s)] for s in SEEDS], 0)); ax.bar(range(N), d); ax.axhline(0, color="k", lw=.8); ax.set_title(f"{A} minus {B}", fontsize=9); ax.set_xlabel("participant (sorted)"); ax.set_ylabel("MAE difference (bpm)")
    plt.tight_layout(); plt.savefig(P / "paired_participant_differences.png", dpi=140); plt.close()

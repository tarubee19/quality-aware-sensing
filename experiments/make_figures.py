"""Final figures from saved predictions / histories only. python -m experiments.make_figures"""
import glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = ["Earring", "Ring", "Watch", "Necklace"]; F = "results/figures/"
def label(m):                                      # readable method names for the figures
    fixed = {"gate_emb": "Gate: embeddings", "proposed_unc": "Gate: emb + quality + motion + uncertainty", "proposed": "Gate: emb + quality + motion",
             "gate_quality": "Gate: quality only", "gate_q_motion": "Gate: quality + motion", "gate_emb_q": "Gate: emb + quality",
             "fixed_uniform": "Fixed uniform fusion", "qdirect": "Quality as weights"}
    if m in fixed: return fixed[m]
    net, rest = m.split("_", 1); net = {"resnet": "ResNet1D", "dcl": "DeepConvLSTM"}[net]
    kind = {"early": "early fusion", "late_mean": "late fusion (mean)", "late_fixedw": "late fusion (weighted)"}
    return f"{net}: {kind.get(rest, rest.replace('single_', '') + ' only')}"
T = pd.read_csv("results/tables/master_comparison.csv"); T = T[~T.method.str.startswith("fft")].sort_values("mae")
fig, ax = plt.subplots(figsize=(10, 7)); y = np.arange(len(T)); ax.barh(y, T.mae, xerr=[T.mae - T.mae_ci_lo, T.mae_ci_hi - T.mae], color="#4c78a8", capsize=2)
ax.set_yticks(y); ax.set_yticklabels([label(m) for m in T.method]); ax.invert_yaxis(); ax.set_xlabel("pooled test MAE (bpm), 95% participant-bootstrap CI"); ax.set_ylabel("method"); ax.set_title("All methods, seed 0 (20 participants)"); plt.tight_layout(); plt.savefig(F + "mae_comparison.png", dpi=150); plt.close()
z = [np.load(f"results/fusion/predictions/proposed_unc_fold{k}_seed0.npz") for k in range(5)]; cat = lambda k: np.concatenate([d[k] for d in z])
p, yv, w, mp = cat("pred"), cat("y"), cat("w"), cat("motion_power")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5)); h = ax[0].hexbin(yv, p, gridsize=60, bins="log", cmap="viridis"); ax[0].plot([40, 200], [40, 200], "r--", lw=1); ax[0].set_xlabel("ECG-derived reference HR (bpm)"); ax[0].set_ylabel("predicted HR (bpm)"); ax[0].set_title("Predicted vs reference HR (seed 0)"); fig.colorbar(h, ax=ax[0], label="windows (log scale)")
ax[1].hist(np.abs(p - yv), bins=np.linspace(0, 20, 81), color="#4c78a8"); ax[1].set_yscale("log"); ax[1].set_xlabel("|error| (bpm)"); ax[1].set_ylabel("windows (log scale)"); ax[1].set_title("Absolute error distribution"); plt.tight_layout(); plt.savefig(F + "pred_vs_reference.png", dpi=150); plt.close()
lm = np.log10(mp + 1e-6).mean(1); b = np.digitize(lm, np.quantile(lm, [1/3, 2/3])); fig, ax = plt.subplots(figsize=(6.5, 4))
for j, n in enumerate(["low", "mid", "high"]): ax.bar(np.arange(4) + j * 0.27, w[b == j].mean(0), 0.27, label=f"{n} motion")
ax.set_xticks(np.arange(4) + 0.27); ax.set_xticklabels(S); ax.set_ylabel("mean gate weight"); ax.set_xlabel("sensor site"); ax.set_title("Gate weight by site and motion level (seed 0)", fontsize=11); ax.legend(); plt.tight_layout(); plt.savefig(F + "gate_weights_by_motion.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(6.5, 4))
for name in ["fixed_uniform", "proposed_unc"]:
    for k in range(5):
        hf = f"results/fusion/runs/{name}_fold{k}_seed0/history.json"
        try: hs = json.load(open(hf)); hs = hs if isinstance(hs, list) else hs.get("history", hs)
        except Exception: continue
        ax.plot([e["val_mae"] for e in hs], color="C0" if name == "fixed_uniform" else "C1", alpha=.6, label={"fixed_uniform": "Fixed uniform fusion", "proposed_unc": "Gated fusion with uncertainty"}[name] if k == 0 else None)
ax.set_xlabel("epoch"); ax.set_ylabel("validation MAE (bpm)"); ax.set_title("Validation error during training (5 folds, seed 0)", fontsize=11); ax.legend(); plt.tight_layout(); plt.savefig(F + "training_curves.png", dpi=150); plt.close(); print("figures written")

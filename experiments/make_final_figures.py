"""Presentation figures for the final results, drawn from results/final_experiments/summaries (no predictions needed).
PYTHONPATH=. python -m experiments.make_final_figures"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
S = "results/final_experiments/summaries/"; F = "results/figures/"
NAMES = {"resnet_earring": "Earring, ResNet1D", "A_dcl_earring": "Earring, DeepConvLSTM", "B_dcl_fusion": "4 sites, DeepConvLSTM fusion",
         "gate_emb": "4 sites, ResNet1D embedding gate", "C_gate_emb_noaux": "4 sites, same gate, no quality supervision",
         "proposed": "4 sites + accel, quality + motion gate"}
order = list(NAMES)
T = pd.read_csv(S + "model_summary.csv").set_index("model").loc[order]; y = np.arange(len(order))[::-1]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.errorbar(T.mae, y, xerr=[T.mae - T.mae_ci_lo, T.mae_ci_hi - T.mae], fmt="o", color="C0", capsize=3, label="mean of 3 seeds, 95% participant-bootstrap CI")
for j in range(3): ax.scatter(T[f"mae_seed{j}"], y + 0.22, s=16, marker="x", color="k", label="individual seeds" if j == 0 else None)
ax.set_yticks(y); ax.set_yticklabels([NAMES[m] for m in order]); ax.set_xlabel("pooled test MAE (bpm, lower is better); axis does not start at 0")
ax.set_ylim(-0.6, len(order) + 0.5); ax.legend(loc="upper right", fontsize=8); ax.set_title("Heart-rate error, 20 participants", fontsize=11)
plt.tight_layout(); plt.savefig(F + "final_mae_by_model.png", dpi=150); plt.close()

C = pd.read_csv(S + "paired_comparisons.csv"); C = C[C.scope == "seed-averaged"].set_index(["A", "B"])
pairs = [("B_dcl_fusion", "A_dcl_earring", "DCL fusion vs DCL earring (primary)"), ("C_gate_emb_noaux", "gate_emb", "No quality supervision vs supervision (primary)"),
         ("B_dcl_fusion", "resnet_earring", "DCL fusion vs ResNet1D earring"), ("B_dcl_fusion", "gate_emb", "DCL fusion vs ResNet1D gate"),
         ("gate_emb", "A_dcl_earring", "ResNet1D gate vs DCL earring")]
r = C.loc[[p[:2] for p in pairs]]; d = r.mean_participant_diff_A_minus_B.values; y = np.arange(len(pairs))[::-1]
fig, ax = plt.subplots(figsize=(9, 3.9))
ax.errorbar(d, y, xerr=[d - r.ci_lo.values, r.ci_hi.values - d], fmt="o", capsize=3); ax.axvline(0, color="k", lw=.8)
ax.set_yticks(y); ax.set_yticklabels([p[2] for p in pairs]); ax.set_xlabel("MAE difference, first minus second (bpm)\nleft of 0 = first is better")
ax.set_title("Paired differences with 95% CI (3 seeds, 20 participants)", fontsize=11)
plt.tight_layout(); plt.savefig(F + "final_paired_differences.png", dpi=150); plt.close()

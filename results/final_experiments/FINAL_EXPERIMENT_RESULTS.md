# Final experiment batch: DeepConvLSTM, fair multi-site fusion, quality-supervision ablation

Question: **Does multi-site fusion help wearable PPG heart-rate estimation?**

Date: 2026-12-19. All numbers are computed from saved test predictions. MAE and RMSE are in bpm.

## 1. Conclusions

| Question | Answer |
|---|---|
| Does DeepConvLSTM fusion beat the ResNet1D earring model? | **Yes on this test set** (-0.198, 95% CI -0.331 to -0.081; 15/20 participants). This mixes two changes (encoder and fusion). |
| Does it beat the DeepConvLSTM earring model? | **Inconclusive.** Lower on average (-0.036 participant-mean, CI -0.110 to +0.045; -0.071 pooled, CI -0.134 to +0.009). Both CIs include zero. |
| Is the direction consistent over three seeds? | **No.** Participant-mean difference is +0.030, -0.055, -0.084 for seeds 0, 1, 2. Only seed 2 has a CI that excludes zero. |
| Do most participants improve? | 12 of 20 (60%, CI 40% to 80%). Not clearly different from half. |
| Does removing quality supervision change performance? | **Yes, it gets worse** in the seed-averaged comparison (+0.070, CI +0.024 to +0.125; better for 4/20). The effect is small and seed-dependent. |
| Are the differences practically meaningful? | Not demonstrated. They are 0.04 to 0.07 bpm, about 2% to 4% of an MAE near 1.9 bpm. Fusion needs four sensors. |
| Verdict on "multi-site fusion improves on the best single site" | **Inconclusive.** Not supported by this evidence, and not ruled out: the CI allows an improvement of about 0.11 bpm. |

## 2. Model summary (seeds 0, 1, 2)

| Model | Architecture | Input | Seeds | MAE | 95% CI (participants) | RMSE | r | Status |
|---|---|---|---|---|---|---|---|---|
| `resnet_earring` | ResNet1D | Earring | 0,1,2 | 2.005 | 1.666 to 2.305 | 3.897 | 0.962 | existing |
| `A_dcl_earring` | DeepConvLSTM | Earring | 0,1,2 | 1.875 | 1.519 to 2.195 | 3.876 | 0.963 | seed 0 existing, 1-2 new |
| `B_dcl_fusion` | 4 DeepConvLSTM encoders, embedding gate | 4 sites | 0,1,2 | 1.804 | 1.484 to 2.116 | 3.539 | 0.969 | new |
| `gate_emb` | 4 ResNet1D encoders, embedding gate | 4 sites | 0,1,2 | 1.833 | 1.556 to 2.122 | 3.366 | 0.972 | existing |
| `C_gate_emb_noaux` | as `gate_emb`, no quality supervision | 4 sites | 0,1,2 | 1.908 | 1.623 to 2.194 | 3.491 | 0.970 | new |
| `proposed` | 4 ResNet1D encoders, embedding + quality + motion gate | 4 sites + accel | 0,1,2 | 1.832 | 1.527 to 2.119 | 3.345 | 0.972 | existing |

MAE, RMSE and r are the metric computed per seed over all pooled test windows, then averaged. This is not a prediction ensemble. The CIs overlap widely; use the paired differences in section 4 to compare models.

### Per seed

| Model | Seed 0 | Seed 1 | Seed 2 | SD |
|---|---|---|---|---|
| `resnet_earring` | 2.032 | 2.024 | 1.958 | 0.041 |
| `A_dcl_earring` | 1.841 | 1.877 | 1.907 | 0.033 |
| `B_dcl_fusion` | 1.823 | 1.832 | 1.758 | 0.040 |
| `gate_emb` | 1.799 | 1.845 | 1.854 | 0.029 |
| `C_gate_emb_noaux` | 1.943 | 1.923 | 1.858 | 0.044 |
| `proposed` | 1.843 | 1.784 | 1.869 | 0.044 |

The earlier seed-0 DeepConvLSTM result (1.841) was the best of its three seeds.

### Participant averages and error tails

| Model | Mean of participant MAEs (CI) | p90 | p95 | p99 |
|---|---|---|---|---|
| `resnet_earring` | 1.965 (1.662 to 2.319) | 3.95 | 5.92 | 16.68 |
| `A_dcl_earring` | 1.803 (1.528 to 2.125) | 3.61 | 5.20 | 15.86 |
| `B_dcl_fusion` | 1.767 (1.493 to 2.084) | 3.62 | 5.08 | 12.18 |
| `gate_emb` | 1.808 (1.549 to 2.111) | 3.67 | 5.21 | 12.71 |
| `C_gate_emb_noaux` | 1.878 (1.597 to 2.212) | 3.79 | 5.37 | 13.33 |
| `proposed` | 1.776 (1.530 to 2.066) | 3.69 | 5.17 | 12.29 |

Descriptive observation: the four-site models have a smaller extreme tail (p99 about 12 to 13) and lower RMSE than the earring models (p99 about 16). No uncertainty was estimated for these tail differences, and they were not a pre-specified comparison.

## 3. What was run

| Experiment | Runs | Wall time | Result |
|---|---|---|---|
| A: DeepConvLSTM earring, seeds 1,2 | 10 of 10 | 28 min | complete |
| B: DeepConvLSTM fusion, seeds 0,1,2 | 15 of 15 | 3 h 07 min | complete |
| C: gate without quality supervision, seeds 0,1,2 | 15 of 15 | 1 h 04 min | complete |

Total 4 h 40 min, one GPU job at a time. No failed or resumed runs appear in the logs. No folds or seeds were dropped. Run times in B varied widely (about 10 to 22 min per run); the cause was not established.

Hardware and software: RTX 3050 6 GB laptop GPU, i5-12450HX, 15.7 GB RAM, Windows 11; Python 3.13.4, PyTorch 2.11.0+cu128. Peak GPU memory per run: A 2.4 GB, B 2.9 GB, C 1.0 GB.

### Data and protocol (unchanged from existing experiments)

- 20 participants; sites Earring, Ring, Watch, Necklace; green PPG at 25 Hz, 200-sample windows, per-window z-score.
- Participant-grouped 5-fold split (fold seed 0), 3 validation participants; test participants per fold: P3 / P2,P8,P12,P16,P19 / P5,P7,P9,P14,P15 / P6,P10,P18,P20 / P1,P4,P11,P13,P17.
- Identical test set for all models: 190,033 windows.
- ECG is used only for reference labels, never as model input.

### Configurations

| | Epochs / patience | Learning rate | Batch | Losses |
|---|---|---|---|---|
| A | 25 / 10 | 5e-4 | 128 | HR L1 |
| B | 25 / 10 | 5e-4 | 128 | HR L1 + site 0.3 + quality 0.2; site dropout 0.15 |
| C | 15 / 4 | 1e-3 | 256 | HR L1 + site 0.3 + quality 0.0; site dropout 0.15 |
| `gate_emb` (existing) | 15 / 4 | 1e-3 | 256 | HR L1 + site 0.3 + quality 0.2; site dropout 0.15 |
| `resnet_earring` (existing) | 15 / 4 | 1e-3 | 256 | HR L1 |

The configuration and comparisons were fixed in `configs/final.yaml` before training.

- **B** replaces only the four encoders of `gate_emb` with the single-site DeepConvLSTM encoder class (embedding size 128, no extra projection; 1,201,805 parameters). It uses the DeepConvLSTM training settings so both DeepConvLSTM arms get the same budget.
- **C** keeps the `gate_emb` architecture and settings, sets the quality-loss weight to 0, and replaces quality labels and scores with zeros. A pre-training check found no gradient on the quality head, a loss that does not depend on quality labels, and outputs unchanged when quality inputs are perturbed.

Pre-training checks also confirmed that B's and C's outputs do not change when quality, accelerometer, motion or label inputs are perturbed.

## 4. Paired participant comparisons

Difference = first model minus second; **negative favours the first**. Participant MAE is averaged over seeds; CIs come from 10,000 paired bootstrap resamples of the 20 participants. "Pooled" weights participants by their number of windows.

| Type | Comparison | Participant diff (CI) | Pooled diff (CI) | First better | Largest gain / loss | Wilcoxon p |
|---|---|---|---|---|---|---|
| primary | B vs A (DCL fusion vs DCL earring) | -0.036 (-0.110, +0.045) | -0.071 (-0.134, +0.009) | 12/20 | 0.35 / 0.50 | 0.31 |
| primary | C vs `gate_emb` (no supervision vs supervision) | +0.070 (+0.024, +0.125) | +0.075 (+0.034, +0.126) | 4/20 | 0.10 / 0.33 | 0.006 |
| secondary | B vs `resnet_earring` | -0.198 (-0.331, -0.081) | -0.201 (-0.290, -0.090) | 15/20 | 0.96 / 0.18 | 0.007 |
| secondary | B vs `gate_emb` | -0.041 (-0.116, +0.037) | -0.029 (-0.114, +0.042) | 13/20 | 0.31 / 0.29 | 0.33 |
| secondary | `gate_emb` vs A | +0.005 (-0.070, +0.081) | -0.042 (-0.134, +0.083) | 9/20 | 0.35 / 0.38 | 0.90 |
| secondary | C vs A | +0.075 (-0.015, +0.168) | +0.033 (-0.068, +0.165) | 9/20 | 0.33 / 0.52 | 0.14 |
| secondary | C vs `resnet_earring` | -0.087 (-0.169, -0.011) | -0.097 (-0.177, -0.004) | 14/20 | 0.54 / 0.20 | 0.09 |

No correction for multiple comparisons was applied.

### Primary comparisons per seed (participant-mean difference)

| Seed | B vs A | First better | C vs `gate_emb` | First better |
|---|---|---|---|---|
| 0 | +0.030 (-0.048, +0.117) | 8/20 | +0.129 (+0.073, +0.196) | 2/20 |
| 1 | -0.055 (-0.166, +0.042) | 13/20 | +0.057 (-0.044, +0.172) | 9/20 |
| 2 | -0.084 (-0.166, -0.002) | 15/20 | +0.025 (-0.070, +0.121) | 11/20 |

### Per fold (pooled MAE difference, seed-averaged)

| Fold (test participants) | B vs A | C vs `gate_emb` |
|---|---|---|
| 0 (1) | -0.178 | +0.066 |
| 1 (5) | -0.053 | +0.075 |
| 2 (5) | -0.121 | +0.214 |
| 3 (4) | +0.004 | +0.016 |
| 4 (5) | +0.010 | +0.004 |

## 5. Interpretation

**Fusion.** A large part of the advantage over the ResNet1D earring model disappears once the single-site model also uses DeepConvLSTM (earring MAE 2.005 to 1.875). What remains for DeepConvLSTM fusion is a small average gain that changes sign between seeds. The same holds for the existing ResNet1D gate, which is level with the DeepConvLSTM earring model.

**Quality supervision.** Removing it raised MAE from 1.833 to 1.908 and hurt 16 of 20 participants on the seed average. Only seed 0 shows a CI excluding zero, and on seed 2 the pooled difference reverses (-0.025). This is moderate evidence that the auxiliary loss helps this architecture. Without it, `gate_emb` is not distinguishable from the DeepConvLSTM earring model. The `gate_emb` model should be described as **quality-supervised**, even though its gate reads only embeddings.

**Ensembles (not single models, not tested for significance).** Averaging the three seeds' predictions gives: B 1.704, `proposed` 1.726, `gate_emb` 1.740, C 1.770, A 1.787, `resnet_earring` 1.917.

## 6. Limitations

- **Training budget.** B's best validation epoch was 23 or later in 11 of 15 runs (6 of 15 for A), so both may be undertrained at the 25-epoch cap, B more so. The budget was not extended after seeing results.
- **Unequal supervision in B vs A.** B receives a per-site loss and training-only quality labels that the single-site model does not.
- **Settings differ between encoder families**, so B vs `gate_emb` is not a pure encoder comparison.
- **Sample size.** 20 participants; fold 0 tests a single participant. The bootstrap captures participant variation, not seed variation in full, and three seeds is few.
- **Exploratory.** These participants have been evaluated many times during the project; there is no untouched held-out cohort.
- **Data.** The aligned four-site subset is 105.6 h, not the 190.95 h reported in the paper. These numbers should not be compared directly with the paper's MAE.
- No clinical claim is made.

## 7. Deviations and changes

- No existing code, configuration, split or result file was modified. 854 pre-existing files had unchanged SHA-256 hashes at the end of the batch.
- New files: `experiments/run_final.py`, `experiments/analyze_final.py`, `results/final_experiments/`, and `experiments/verify_final.py`.
- Seed-0 DeepConvLSTM earring predictions were reproduced exactly from the saved checkpoints in all five folds (inference only, not retraining).

## 8. Verification

- 18 model-seed combinations: 5 folds each, 190,033 windows, 20 participants, no duplicate windows, finite predictions, identical participant IDs, timestamps and references across models.
- Per-seed MAE and mean RMSE recomputed by a separate script match the summary tables; seed-averaged paired differences match, and CIs agree within 0.004 under a different bootstrap seed.
- Unit tests: 44 passed.

## 9. Reproduce

From the repository root, with the cached data in `data/`:

```
PYTHONPATH=. .venv/Scripts/python.exe -m experiments.run_final --exp A
PYTHONPATH=. .venv/Scripts/python.exe -m experiments.run_final --exp B
PYTHONPATH=. .venv/Scripts/python.exe -m experiments.run_final --exp C
PYTHONPATH=. .venv/Scripts/python.exe -m experiments.analyze_final
PYTHONPATH=. .venv/Scripts/python.exe -m experiments.verify_final
```

Runs with existing predictions are skipped and interrupted runs resume from the last checkpoint. A clean rerun needs an empty output folder and may not be bit-identical on GPU.

## 10. Files

| File | Content |
|---|---|
| `summaries/run_level_metrics.csv` | per model, seed and fold |
| `summaries/participant_metrics.csv` | per participant |
| `summaries/paired_comparisons.csv` | all comparisons, seed-averaged and per seed |
| `summaries/per_fold_comparisons.csv` | per-fold differences |
| `summaries/model_summary.csv` | model table |
| `summaries/config_inventory.csv` | every run, checkpoint, epochs and time |
| `configs/final.yaml` | pre-specified settings and comparisons |
| `plots/` | MAE by model; paired participant differences |
| `logs/` | training logs and timing |

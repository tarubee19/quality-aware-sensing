# Does Multi-Site Fusion Help Wearable PPG Heart-Rate Estimation?

**An independent reproduction and participant-level evaluation on the Multi-site PPG dataset**

*Research use only. No clinical claim is made. No new sensor-fusion method is claimed. Result numbers come from files produced by the code in this repository (`results/`); data, caches, checkpoints and per-window predictions are not committed.*

## Summary

Multi-site PPG (Shao et al., arXiv:2605.17859) records photoplethysmography at the earring, ring, watch and necklace. We re-implemented single-site and fusion baselines for heart-rate (HR) estimation and asked whether combining the four sites beats the best single one.

1. **The earring is by far the strongest site.** With ResNet1D (seed 0): 2.03 bpm MAE, against 5.27 (ring), 7.80 (watch) and 8.59 (necklace).
2. **Fusion beats a ResNet1D earring model but does not conclusively beat a DeepConvLSTM earring model.** Over three seeds: ResNet1D earring 2.005, DeepConvLSTM earring 1.875, DeepConvLSTM fusion 1.804 bpm. The paired participant difference between the last two is -0.036 bpm (95% CI -0.110 to +0.045); it changes sign between seeds.
3. **Quality supervision helped one fusion architecture slightly.** Removing the auxiliary quality-label loss raised MAE by 0.070 bpm (participant mean; CI 0.024 to 0.125).
4. **Explicit quality and motion inputs to the gate showed no measurable benefit** over a gate reading learned embeddings only, and motion features did not improve prediction of our quality label.
5. **No practical advantage of wearing four sensors has been established.** The differences against the best single site are a few hundredths of a bpm.

## 1. Motivation and background

Wrist PPG degrades with movement and poor skin contact. A second or third body site might cover for a bad signal, at the cost of more hardware. The dataset paper reports that simple four-site early fusion gave no clear gain over the earring and names adaptive, quality-aware fusion as future work. We test a standard version of that idea and check how much the answer depends on the single-site baseline.

Prior work already covers the ingredients: quality-weighted multi-site fusion (Meier & Holz 2024), learned cross-site fusion (Kadem & Zheng 2026), quality- and motion-conditioned gating (MoWaveQFormer, 2026), uncertainty-based rejection (BeliefPPG, 2023). See section 13.

## 2. Research question

Does combining multiple wearable PPG locations provide a reliable heart-rate estimation advantage over the strongest individual sensor, and does quality supervision improve the fusion process?

## 3. Dataset

Multisite-PPG (Hugging Face `snowballlab/Multisite-PPG`, CC BY-NC 4.0): 20 participants (19 F / 1 M, age 20-51, Fitzpatrick I-V), four sites, green and IR PPG plus 3-axis accelerometer at 100 Hz, ECG-derived reference HR, 8 s windows with a 1 s stride, recorded in daily life. Per-site window counts match the paper exactly (692,577 / 774,046 / 904,541 / 904,550 for earring / ring / watch / necklace). No window was removed by the finite-value, HR-range [30, 210] or flat-signal filters.

**Unresolved discrepancy.** Aligning the four sites with the original code's rule (window start times within 500 ms) gives **380,055 windows = 105.6 h**. The paper reports 190.95 h of four-site overlap. We could not reproduce it and do not know why. All head-to-head comparisons here use the 105.6 h subset.

Accelerometer units are undocumented, so motion power is a relative quantity. Reference HR errors are not quantified.

![Dataset overview](../results/figures/dataset_overview.png)

*Figure 1. Recording coverage per participant and site, and the distribution of reference heart rate. Coverage varies widely between participants.*

## 4. Signal-processing pipeline

Green PPG: per-window mean removal, polyphase resampling from 100 to 25 Hz (200 samples), per-window z-score. No parameter is fitted across windows. Accelerometer: mean-removed per window and resampled to 25 Hz. ECG is used only to provide the reference label and is never a model input.

Removing the mean before resampling is our change: resampling a large DC offset created edge transients. We found this in development, rebuilt the cache and added a regression test.

![Example window](../results/figures/example_synchronized_window.png)

*Figure 2. One synchronised window. The four sites differ visibly in signal shape at the same moment.*

## 5. Model architectures

* **Single-site:** ResNet1D (738,753 parameters) and DeepConvLSTM (294,081), independent implementations.
* **Baselines:** early fusion (four input channels), late fusion (mean and validation-weighted mean), fixed uniform fusion of embeddings, FFT peak heuristic, NeuroKit2 (subsample only).
* **Gated fusion:** one encoder per site, per-site HR heads, a masked softmax gate over available sites. Gate inputs can be embeddings (`gate_emb`), a quality score, motion features, or combinations (`proposed` uses all three). `gate_emb` has 3,000,717 parameters.
* **DeepConvLSTM fusion:** `gate_emb` with its four encoders replaced by DeepConvLSTM encoders (1,201,805 parameters).
* **Quality supervision:** all learned fusion variants are trained with an auxiliary loss on a per-site quality label, including `gate_emb`, whose gate has no quality *input*. The label marks a window acceptable if an FFT HR estimate is within 5 bpm of the ECG HR. It is an estimator-derived proxy, not ground-truth signal quality.

## 6. Experimental design

* **Participant-grouped 5-fold cross-validation** with 3 validation participants inside each training partition; train, validation and test participants are disjoint. Test participants per fold: P3 / P2, P8, P12, P16, P19 / P5, P7, P9, P14, P15 / P6, P10, P18, P20 / P1, P4, P11, P13, P17. Fold 0 has one test participant (folds were balanced by window count), so results are pooled.
* Every 6th aligned window for training and validation, every 2nd for testing. All methods use the same 190,033 test windows.
* Model selection and early stopping use validation participants only.

| Item | Dataset paper | This work |
|---|---|---|
| Evaluation | 20-fold leave-one-subject-out | participant-grouped 5-fold |
| Validation | window-level 80/20 split within training participants | 3 held-out participants |
| Training participants per fold | 19 | 12 to 16 |
| Windows | all | stride 6 s train/val, 2 s test |
| DeepConvLSTM | as published | BatchNorm added; lr 5e-4, batch 128, up to 25 epochs |

**Our numbers are not directly comparable with the paper's.** Training-set size, validation scheme, window sampling and model details all differ, and so does the four-site subset.

### Training and validation

Adam, L1 HR loss, mixed precision, gradient clipping, early stopping on validation-participant MAE.

| Model family | Max epochs / patience | lr | Batch |
|---|---|---|---|
| ResNet1D single-site and ResNet1D fusion | 15 / 4 | 1e-3 | 256 |
| DeepConvLSTM single-site and DeepConvLSTM fusion | 25 / 10 | 5e-4 | 128 |

Fusion losses: HR, plus site heads (0.3), quality label (0.2), uncertainty (0.1, only for the uncertainty variant), with 15% site dropout. DeepConvLSTM first collapsed to a constant output on noisy sites under the ResNet settings; those runs were discarded and it was rerun with its own settings.

### Why the 25-epoch limit matters

In **11 of 15** DeepConvLSTM fusion runs the best validation epoch was 23 or later (6 of 15 for the DeepConvLSTM earring model). Both may be undertrained, the fusion model more so. A longer budget could change the fusion-versus-earring difference in either direction. The budget was not extended after seeing test results, so this stays an open question rather than a reason to read the result as positive.

## 7. Evaluation metrics

* **MAE:** mean absolute difference between predicted and ECG-derived heart rate, in bpm; the primary metric.
* **RMSE:** root mean squared difference, in bpm; more sensitive to large errors.

The participant is the unit of analysis; windows are not independent. For each participant, MAE is computed per seed and averaged over seeds; model differences are paired within participants; CIs use 10,000 bootstrap resamples of the 20 participants. The two primary comparisons and five secondary ones were written down before the final batch was trained. No multiplicity correction is applied. Because these participants had been evaluated many times before, the analysis is exploratory.

## 8. Results

### 8.1 Main results (seeds 0, 1, 2)

| Model | Input | MAE (bpm) | 95% CI | RMSE | Seeds 0 / 1 / 2 |
|---|---|---|---|---|---|
| ResNet1D | earring | 2.005 | 1.666-2.305 | 3.897 | 2.032 / 2.024 / 1.958 |
| DeepConvLSTM | earring | 1.875 | 1.519-2.195 | 3.876 | 1.841 / 1.877 / 1.907 |
| DeepConvLSTM fusion | 4 sites | 1.804 | 1.484-2.116 | 3.539 | 1.823 / 1.832 / 1.758 |
| ResNet1D gate (`gate_emb`) | 4 sites | 1.833 | 1.556-2.122 | 3.366 | 1.799 / 1.845 / 1.854 |
| Same gate, no quality supervision | 4 sites | 1.908 | 1.623-2.194 | 3.491 | 1.943 / 1.923 / 1.858 |
| Quality + motion gate (`proposed`) | 4 sites + accel | 1.832 | 1.527-2.119 | 3.345 | 1.843 / 1.784 / 1.869 |

MAE and RMSE are computed per seed over all test windows and then averaged (not a prediction ensemble). CIs resample participants.

![MAE by model](../results/figures/final_mae_by_model.png)

*Figure 3. Three-seed MAE with 95% participant-bootstrap CIs; crosses are individual seeds. The axis does not start at zero.*

### 8.2 Fusion experiments

**Against the ResNet1D earring model** fusion is better by 0.16 to 0.20 bpm. For DeepConvLSTM fusion this comparison changes the encoder and the number of sites at once, so it is not evidence for fusion alone.

**Against the DeepConvLSTM earring model** the result is inconclusive. Per seed the participant-mean difference is +0.030, -0.055, -0.084; only seed 2 has a CI excluding zero. The ResNet1D gate is level with this baseline.

**Comparison with the paper.** On its four-site subset the paper reports ResNet1D earring 1.84, earring+ring 1.82, all four 1.89 (Table 4), and DeepConvLSTM earring 1.65, all four 1.65 (Table 9, PPG only). Those are early-fusion models under leave-one-subject-out, so the absolute values cannot be compared with ours. Qualitatively, the paper also finds no clear gain for four sites over the earring. Our own ResNet1D early fusion (1.99 vs 2.03, one seed) agrees; our DeepConvLSTM early fusion was worse than the earring (2.08 vs 1.84, one seed). The site ordering (earring, ring, watch, necklace) also matches.

**Seed-0 ablations of the ResNet1D models** (one seed, 95% CI):

| Method | MAE | Method | MAE |
|---|---|---|---|
| Early fusion | 1.99 | `gate_quality` | 1.88 |
| Late fusion, mean / validation-weighted | 5.21 / 3.84 | `gate_q_motion` | 1.91 |
| Fixed uniform embedding fusion | 1.94 | `gate_emb_q` | 1.93 |
| Quality used directly as weights | 2.04 | `proposed` + uncertainty | 1.84 |

![All methods, seed 0](../results/figures/mae_comparison.png)

*Figure 4. All methods, seed 0 only. The order among the best methods changes between seeds.*

**Capacity and ensembling control.** Averaging the predictions of three ResNet1D earring models gives 1.917 bpm. Three-seed ensembles of the fusion models reach 1.70 to 1.74, but the DeepConvLSTM earring ensemble reaches 1.79. Fusion models also have more parameters than the single-site models, which these experiments do not control for.

**Gate weights** (seed 0, uncertainty variant): mean weight on the earring is 0.65, 0.83 and 0.92 in the low, middle and high motion terciles.

![Gate weights](../results/figures/gate_weights_by_motion.png)

*Figure 5. Mean gate weight by site and motion tercile (`proposed_unc`, seed 0).*

**Missing sites (test-time masking, seed 0).** Without the earring, no combination gets below 4 bpm (ring+watch+necklace 5.2-5.5). The fixed uniform model degrades to 4.2 bpm on the earring alone; the gated models do not. Masking a trained model is not the same as a physically absent sensor or retraining on a subset.

### 8.3 Quality, motion and uncertainty analyses (seed 0)

#### 8.3.1 Quality-supervision ablation
This is the three-seed result of section 8.1: same architecture and settings, quality-loss weight set to zero and quality labels replaced by zeros. The effect (0.070 bpm participant mean, 0.075 pooled) is small. Only seed 0 shows it clearly on its own; on seed 2 the pooled difference reverses (-0.025). It concerns one architecture and one definition of quality.

#### 8.3.2 Predicting the quality label
Pooled AUROC (gradient boosting on 23 hand-crafted features): earring 0.78, ring 0.93, watch 0.94, necklace 0.93; prevalence of acceptable windows 93%, 62%, 40%, 33%. Because the label comes from the FFT estimator, high AUROC means "predicts when an FFT estimator is right".

#### 8.3.3 Motion
Adding motion features changed quality-label AUROC by +0.008, -0.002, +0.0004 and -0.005 (earring, ring, watch, necklace); all CIs span zero. Motion is still associated with error: ResNet1D earring MAE rises from 1.80 to 2.37 across motion terciles.

![Motion vs quality](../results/figures/motion_vs_quality.png)

*Figure 6. Accelerometer motion power versus the acceptable fraction and error.*

#### 8.3.4 Error against the ECG reference
Independent of the quality label: participant-mean MAE of `proposed` rises from 1.52 to 2.35 bpm from the lowest to the highest motion quartile. Errors are large at high HR (5.6 bpm at 110-140; 46 bpm above 140, from only 626 windows), consistent with regression toward the resting range.

#### 8.3.5 Uncertainty and selective prediction

| Retained windows | 100% | 90% | 80% | 70% | 50% | 30% |
|---|---|---|---|---|---|---|
| MAE (bpm) | 1.84 | 1.60 | 1.54 | 1.51 | 1.49 | 1.42 |

CIs are wide and the 30% interval overlaps the 100% one. Ranking is weak (Spearman 0.19 with absolute error) and no better than the quality score (risk-coverage AUC 1.443 vs 1.435; random 1.840). Calibration is poor (error 0.107); validation-based recalibration made it worse (0.177).

![Uncertainty](../results/figures/uncertainty.png)

*Figure 7. Selective prediction and calibration.*

#### 8.3.6 Other sensitivity checks
* Quality threshold 2.5 / 5 / 10 bpm: downstream MAE 1.83 / 1.84 / 1.92; no clear difference.
* Cropped input (not re-windowed): 8 s 2.03, 6 s 2.24, 4 s 2.95 bpm against the same 8 s reference. This does not establish a best window length.

## 9. Participant-level analysis

### 9.1 Paired comparisons

| Comparison (first minus second; negative favours first) | Difference (95% CI) | First better |
|---|---|---|
| **Primary:** DCL fusion - DCL earring | -0.036 (-0.110, +0.045) | 12/20 |
| **Primary:** no supervision - `gate_emb` | +0.070 (+0.024, +0.125) | 4/20 |
| DCL fusion - ResNet1D earring | -0.198 (-0.331, -0.081) | 15/20 |
| DCL fusion - `gate_emb` | -0.041 (-0.116, +0.037) | 13/20 |
| `gate_emb` - DCL earring | +0.005 (-0.070, +0.081) | 9/20 |
| no supervision - DCL earring | +0.075 (-0.015, +0.168) | 9/20 |
| no supervision - ResNet1D earring | -0.087 (-0.169, -0.011) | 14/20 |

Weighted by window instead of by participant, the two primary differences are -0.071 (CI -0.134, +0.009) and +0.075 (CI +0.034, +0.126).

![Paired differences](../results/figures/final_paired_differences.png)

*Figure 8. Paired participant differences with 95% CIs.*

### 9.2 Consistency across participants (exploratory)

* Against the **ResNet1D** earring model (three seeds), `gate_emb` is better for 16 of 20 participants and `proposed` for 15.
* Against the **DeepConvLSTM** earring model, `gate_emb` is better for 9 of 20 and DeepConvLSTM fusion for 12 of 20. The share of participants who benefit therefore depends strongly on the single-site baseline.
* Tail error: 99th percentile 16.7 (ResNet1D earring) and 15.9 (DeepConvLSTM earring) versus 12.2 to 12.7 for the fusion models with quality supervision. No CI was estimated for the three-seed tails and this was not a planned comparison.
* HR and motion subgroups were examined; none gives a finding robust enough to report as a claim (`results/analysis/`).

## 10. Discussion

**Multi-site sensing has potential.** The four-site models have the lowest average errors and smaller extreme tails. Against a strong single-site model, however, the average advantage is a few hundredths of a bpm and is not consistent across seeds or participants.

**The baseline shapes the conclusion.** Against ResNet1D on the earring, fusion looks clearly useful. Against DeepConvLSTM on the earring, it does not yet. Comparisons of sensor configurations should therefore include a strong single-site model.

**Quality supervision may carry information into fusion.** Removing the auxiliary loss raised error, although the gate never read the quality prediction. One explanation, not tested here, is that the loss shapes the encoders' representations.

**Participant-level evaluation matters.** Window-level averages are dominated by participants with long recordings; paired participant comparisons show how widely the benefit varies.

## 11. Limitations and interpretation

* 20 participants, mostly female; three seeds; fold 0 tests one participant.
* DeepConvLSTM training was often still improving at the epoch limit (section 6).
* DeepConvLSTM fusion receives a per-site loss and training-only quality labels that the single-site model does not.
* Capacity is not matched between fusion and single-site models.
* 5-fold rather than leave-one-subject-out; our baselines are weaker in absolute terms than the paper's.
* The 190.95 h versus 105.6 h overlap discrepancy is unresolved.
* The paper's PPG + accelerometer-z input experiment was not reproduced; accelerometer data enters only the gate.
* Several analyses are seed 0 only (sections 8.2 and 8.3).
* Participants have been examined repeatedly; there is no untouched hold-out cohort.
* Green PPG only as model input; IR is used only in quality features.
* Not validated for any clinical or consumer use.

## 12. Future research directions

Longer training budget chosen on validation data only; leave-one-subject-out; retraining per site subset (especially earring + ring); capacity-matched single-site controls; an independent signal-quality annotation; a second multi-site dataset; more high-HR data.

## 13. References

* Shao et al., *Multi-site PPG* (arXiv:2605.17859): dataset and baselines.
* Meier & Holz, arXiv:2412.17538: fusion of multi-site PPG weighted by a signal-quality measure.
* Kadem & Zheng, arXiv:2611.28366: cross-attention fusion across body sites.
* MoWaveQFormer, arXiv:2609.16248: quality-gated, motion-aware PPG model.
* Bieri et al., *BeliefPPG*, UAI 2023: uncertainty-aware HR estimation with rejection.
* A separate public repository by the same author, `tarubee19/wearable-ppg-signal-quality-hr`, reports a signal-quality index, PPG + accelerometer fusion and selective prediction on the earring of the same dataset. We do not present those elements as new.

The summaries of the related studies come from a targeted search; they were not all read in full, and this is not a systematic review.

## Reproduction

See `README.md` for commands and for which workflows have not been run end to end. Full tables for the final batch: `results/final_experiments/FINAL_EXPERIMENT_RESULTS.md`.

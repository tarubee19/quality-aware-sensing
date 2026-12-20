# Experimental protocol (frozen before final experiments)

> **Update: DeepConvLSTM (single-site and fusion) uses lr 5e-4, batch 128, up to 25 epochs, patience 10, with added BatchNorm; the lr/batch/epoch values under Models apply to ResNet1D. Seeds and the final comparisons are in `results/final_experiments/configs/final.yaml`.**

## Data
* Source: released 8 s windowed files (`ppg_windowed_data`), 20 participants x 4 sites. Per-window ECG-derived reference HR (`hr_gt`)
  is the **target and evaluation reference only**; ECG waveforms are not cached and never enter any model. [I]
* Preprocessing (`src/data/cache.py`, config `configs/data.yaml`): per-window mean removal, polyphase resampling 100->25 Hz (200 samples),
  per-window z-scoring (no fitted parameters => no train/test leakage); accelerometer mean-removed per window and resampled to 25 Hz;
  window DC level/AC spread kept as quality features. Exclusion rules identical to the original pipeline (non-finite, HR outside 30-210,
  flat signal): **0 windows were excluded** on this release (see `results/tables/dataset_site_stats.csv`). [V]
* **Common synchronized subset:** windows for which all four sites have a window with start time within 500 ms of the reference site
  (rule from the original `aligned_4device.py`). 380,055 windows (105.6 h), 20 participants. All head-to-head comparisons (single sites,
  early/late/fixed/adaptive fusion, ablations) use exactly this subset and the same test windows. [V]

## Splits (leakage control)
* Participant-grouped 5-fold cross-validation (4 test participants/fold, balanced greedily by window count; `fold_seed=0`).
  Inside each training partition 3 participants form the **validation set** (model selection / early stopping / thresholds / calibration);
  the rest train. All three sets are participant-disjoint (asserted in code and tests). Test participants are not touched until final prediction.
* **Deviation from the paper [P]:** the paper uses 20-fold LOSO with a window-level 80/20 train/val split inside the training participants.
  Window-level validation of 1 s-stride overlapping windows leaks near-duplicates into validation; we use participant-level validation.
  We use 5-fold (not 20-fold LOSO) for compute reasons, so absolute numbers are not directly comparable to the paper's per-participant LOSO means.
  Reported metrics: pooled-window metrics and participant-mean metrics (the paper's convention) are both provided.
* Training windows: every 6th aligned window (stride 6 s); validation every 6th; **test every 2nd** (identical for all methods).

## Models / baselines
Traditional: band-passed FFT peak (own implementation, 25 Hz), NeuroKit2 (Elgendi) on 100 Hz windows. Deep: ResNet1D, DeepConvLSTM
(independent implementations of the architectures described in [P] Table 6; **not** the GPL reference code). Single-site (4), early fusion
(4-channel stack), late fusion (mean of single-site predictions; fixed inverse-validation-MAE weights). Training: Adam, L1 loss, lr 1e-3,
batch 256, <=15 epochs, early stopping (patience 4) on validation-participant MAE, AMP fp16.

## Quality labels (operational, task-specific)
Site-window acceptable iff |HR_fft(site) - HR_ecg| <= tau; tau in {2.5, 5, 10} bpm; **primary tau = 5 bpm fixed a priori** (conventional HR-accuracy
tolerance) and sensitivity reported for the others; operating thresholds (max-F1) chosen on validation participants only. ECG is a label source
only. Caveat: the label measures reliability of a *spectral* HR estimator, not waveform quality in general.

## Statistics
Participant-level cluster bootstrap (resample the 20 participants with replacement, 2000 resamples) for CIs; paired participant bootstrap for
differences between methods. Random-seed repetition where compute allows (stated per result). No significance claims without CIs excluding 0.

## Compute
All reported results were trained locally on an RTX 3050 6 GB laptop GPU.

# Model card: multi-site PPG heart-rate fusion (research prototype)

**Not a medical device. Not validated for any clinical or consumer use. No novel architecture is claimed.**

- **Task:** heart rate (bpm) from synchronized 8 s windows of 4-site green PPG (25 Hz), optionally with accelerometer. Reference: ECG-derived HR; ECG is never an input.
- **Models:** single-site ResNet1D / DeepConvLSTM; gated fusion with per-site ResNet1D or DeepConvLSTM encoders (masked softmax; a missing site gets weight 0). Learned fusion variants are trained with an auxiliary quality-label loss.
- **Data:** Multisite-PPG, 20 participants (19 F / 1 M, age 20-51, Fitzpatrick I-V), 105.6 h four-site subset. Participant-grouped 5-fold CV.
- **Performance (3 seeds, pooled test MAE):** ResNet1D earring 2.005; DeepConvLSTM earring 1.875; DeepConvLSTM fusion 1.804; ResNet1D embedding gate 1.833; same gate without quality supervision 1.908. Not comparable with the dataset paper's leave-one-subject-out numbers.
- **Main conclusion:** DeepConvLSTM fusion is **not conclusively better** than DeepConvLSTM on the earring alone (-0.036 bpm, 95% CI -0.110 to +0.045). No practical advantage of four sensors is established.
- **Training caveat:** DeepConvLSTM fusion was still improving near the 25-epoch limit in 11 of 15 runs.
- **Failure modes:** high heart rates are poorly estimated (seed 0: MAE 5.6 bpm at 110-140 bpm, far higher above 140, few windows); error rises with motion; ring, watch and necklace alone are poor (5-9 bpm); the gate relies mostly on the earring.
- **Uncertainty (seed 0):** weak error ranking (Spearman 0.19), poor calibration (0.107).
- **Quality score:** predicts whether an FFT estimator is within 5 bpm of ECG HR; a proxy, not ground-truth signal quality.
- **Limitations:** see `docs/RESEARCH_REPORT.md` section 11.
- **Checkpoints:** produced locally under `results/`; not committed.
- **Licence:** code MIT; data CC BY-NC 4.0 (non-commercial).

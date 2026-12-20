# Research background

## Source work

*Multi-site PPG: An In-the-Wild Physiological Dataset from Emerging Multi-site Wearables* (Shao et al., arXiv:2605.17859v2). Four custom wearables (earring, ring, watch, necklace) record green and infrared PPG, 3-axis accelerometer and temperature in free-living conditions; a chest strap provides ECG, from which reference heart rate is derived. The study has 20 participants and 355-367 h of raw data per site, cut into 8 s windows with a 1 s stride.

The paper already:

* benchmarks heuristic, supervised and self-supervised methods under 20-fold leave-one-subject-out evaluation, with best per-site MAE of 2.30 (earring), 5.13 (ring), 8.37 (watch) and 8.68 bpm (necklace);
* finds that two-device early fusion helps modestly while four-device fusion gives no clear gain;
* reports small gains from adding one accelerometer axis for ring and watch;
* shows that error grows with motion at every site;
* names adaptive fusion that accounts for differing signal quality as future work.

## Related directions

Quality-weighted multi-site fusion (Meier & Holz, 2024), cross-site attention (Kadem & Zheng, 2026), PPG-motion cross-attention (Kasnesis et al.) and uncertainty-aware heart-rate estimation (BeliefPPG, Bieri et al., 2023) already exist. None of these ideas is claimed as new here.

## Motivation

The paper's observation that naive four-site fusion does not help raises a practical question: is the extra hardware uninformative, or does it need a model that weighs each site according to how reliable it is? This project examines that question under participant-independent evaluation.

## Hypotheses and outcomes

| | Hypothesis | Outcome |
|---|---|---|
| H1 | Single-site accuracy is highest at the earring, then the ring, with watch and necklace weaker | Supported |
| H2 | Conventional (early or fixed) four-site fusion does not beat the best single site | Supported: no conventional variant clearly beat the earring |
| H3 | Quality estimates identify unreliable windows on held-out participants | Supported (AUROC 0.78-0.94 for an estimator-derived label) |
| H4 | Accelerometer features add information about quality beyond PPG features | Not supported |
| H5 | Adaptive gating reduces error relative to fixed fusion, especially during motion | Partly: two learned gates improved on fixed fusion (seed 0); explicit quality and motion inputs added nothing over embeddings; a motion-specific advantage was not established |
| H6 | Predicted uncertainty ranks errors better than chance and can be calibrated | Ranking supported; calibration not achieved |

Details and confidence intervals are in the [research report](RESEARCH_REPORT.md).

## Provenance and licence

The dataset is released under CC BY-NC 4.0 with IRB approval and pseudonymised participants. Raw data are not included in this repository; `python -m src.data.download` retrieves them from Hugging Face.

# Dataset specification (verified from files, not only from the paper)

- Source: Hugging Face `snowballlab/Multisite-PPG` (windowed subset, 5.4 GB). Licence CC BY-NC 4.0, so data is git-ignored.
- 20 participants, 4 sites: Earring, Ring, Watch, Necklace. Demographics: 19 F / 1 M, ages 20-51, Fitzpatrick I-V.
- Per (participant, site) arrays: `ppg_green`, `ppg_ir`, `accel_x/y/z` (N x 800, 100 Hz, 8 s), `ecg` (N x 1500), `ecg_valid_len`, `hr_gt`, `t0_ms`, `t1_ms`, `n_peaks`, `ppg_fs`=100. Stride 1 s.
- Window counts per site: 692,577 / 774,046 / 904,541 / 904,550 (Earring / Ring / Watch / Necklace); reproduces the paper exactly.
- Coverage hours: 229.68 / 254.04 / 290.24 / 290.07 (paper: 229.66 / 254.02 / 290.23 / 290.06).
- No windows were removed by finite / HR-range [30,210] / flat-signal filters.
- Four-site common synchronized subset (nearest `t0`, 500 ms tolerance): 380,055 windows = 105.6 h. The paper reports 190.95 h; this is NOT reproduced and the cause is unknown (see assumptions.md).
- Accelerometer unit is not documented; motion power is treated as relative.
- ECG-derived `hr_gt` is the reference label only; ECG is never a model input.
- Model input cache: green/IR resampled to 25 Hz (200 samples, per-window mean removed before resampling, z-scored), accel 3x200.

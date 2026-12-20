# Source and assumption register

| # | Fact / decision | Source | Status |
|---|---|---|---|
| 1 | 20 participants, 4 sites (Earring, Ring, Watch, Necklace); each site records green+IR PPG, 3-axis accel at 100 Hz, temp 1 Hz | Paper Table 2, dataset card | confirmed (windowed files contain ppg_green, ppg_ir, accel_x/y/z at 100 Hz, `ppg_fs`=100) |
| 2 | Polar H10 ECG 130 Hz, Polar accel 25 Hz; ECG-derived HR via Pan-Tompkins w/ quality screening | Paper 3.3.3, App. B.1 | taken from paper; ECG waveforms are in the windowed files (1500 samples/window) but not used by us |
| 3 | Windows: 8 s, stride 1 s | dataset card | confirmed (t0 diffs ~1000 ms; t1-t0 ~7995 ms) |
| 4 | Window counts per site 692,577 / 774,046 / 904,541 / 904,550 | Paper 3.3.2 | **reproduced exactly** from files (`dataset_manifest.json`) |
| 5 | "190.95 h with all four devices simultaneously available" | Paper 3.3.2 | **not reproduced**: strict start-time alignment (500 ms, original code rule) gives 380,055 windows = 105.6 h; looser time-coverage intersection gives ~152.6 h. Cause unknown; we use the original code's rule |
| 6 | Accelerometer unit | not stated in the card | **unknown**; values look g-scaled (\|a\|~1 at rest, max ~5). Our motion power is mean squared dynamic-acceleration magnitude per window in "native units^2" - **not** comparable to the paper's "0-5 motion-power" bins |
| 7 | Skin temperature, activity logs | dataset card | not used (activity logs are sparse, user-reported; we do **not** interpret motion as specific activities) |
| 8 | Paper's protocol: 20-fold LOSO, window-level 80/20 val | Paper B.3 | we deviate (participant-grouped 5-fold + participant-level validation) - see experimental_protocol.md |
| 9 | Paper preprocessing: polyphase resample to 25 Hz, per-window z-score, no band-pass | Paper B.3 | followed, except we remove the window mean before resampling (zero-padded polyphase filtering of a ~1e4 DC offset otherwise creates edge transients; found and fixed during development, covered by a unit test) |
| 10 | Licence CC BY-NC 4.0 | dataset card | raw/windowed data not redistributed; `data/` git-ignored |
| 11 | Quality label definition (FFT-HR error <= tau) | ours | operational definition, see protocol |
| 12 | Original reference code is GPL-3.0 (adapted from WildPPG) | repo headers | we wrote independent implementations and do not copy code |
| 13 | Demographics: 19 F / 1 M, age 20-51, Fitzpatrick I-V | `participants_demographics.csv` | confirmed |

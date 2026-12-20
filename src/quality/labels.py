"""Operational signal-quality labels. DEFINITION (task-specific, not a physical ground truth of waveform quality):
a site-window is 'acceptable' when the HR estimated from that site's PPG by a *non-learned* spectral estimator
(band-passed FFT peak) is within tau bpm of the ECG-derived reference HR. The continuous target is
log1p(|HR_fft - HR_ecg|). ECG is used for labels only, never as an input to any quality model."""
import numpy as np

TAUS = (2.5, 5.0, 10.0)


def hr_error(fft_hr, ref_hr):
    return np.abs(fft_hr - ref_hr[:, None]) if fft_hr.ndim == 2 else np.abs(fft_hr - ref_hr)


def binary_labels(err, tau):
    return (err <= tau).astype(np.int8)


def continuous_target(err):
    return np.log1p(err).astype(np.float32)

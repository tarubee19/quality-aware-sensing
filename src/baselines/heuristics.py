"""Traditional (non-learned) HR estimators on 8 s windows. Operate on raw-ish 100 Hz or 25 Hz green PPG."""
import numpy as np
from scipy.signal import butter, filtfilt, welch


def bandpass(x, fs, lo=0.7, hi=3.5, order=3):
    b, a = butter(order, [lo, hi], btype="band", fs=fs)
    return filtfilt(b, a, x, axis=-1)


def fft_hr(x, fs, lo_bpm=40, hi_bpm=180, nfft=8192):
    """Dominant spectral peak of the band-passed window. x: (N, T). Returns bpm (N,), peak-prominence ratio (N,)."""
    xf = bandpass(np.asarray(x, np.float64), fs)
    xf = xf - xf.mean(-1, keepdims=True)
    w = np.hanning(xf.shape[-1])
    S = np.abs(np.fft.rfft(xf * w, n=nfft, axis=-1)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs) * 60
    band = (f >= lo_bpm) & (f <= hi_bpm)
    Sb = S[:, band]; fb = f[band]
    k = Sb.argmax(1)
    # spectral purity: fraction of in-band power within +/-6 bpm of the dominant peak
    near = np.abs(fb[None, :] - fb[k][:, None]) <= 6.0
    ratio = (Sb * near).sum(1) / (Sb.sum(1) + 1e-12)
    return fb[k], ratio


def neurokit_hr(window, fs):
    """NeuroKit2 ppg_clean + ppg_peaks (Elgendi), HR = 60/median IBI, as in the paper's heuristic setting."""
    import neurokit2 as nk
    try:
        clean = nk.ppg_clean(window, sampling_rate=fs, method="elgendi")
        _, info = nk.ppg_peaks(clean, sampling_rate=fs, method="elgendi", correct_artifacts=False)
        pk = np.asarray(info["PPG_Peaks"])
        if len(pk) < 3: return np.nan
        return 60.0 / (np.median(np.diff(pk)) / fs)
    except Exception:
        return np.nan

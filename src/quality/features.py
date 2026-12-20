"""Hand-crafted per-site PPG signal-quality + motion features. Inputs are inference-time quantities only
(PPG, accelerometer, window statistics). ECG is never used here; it only defines training LABELS (see labels.py).

All features are vectorised over (N windows). Window = 8 s @ 25 Hz (200 samples), green_z already z-scored.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew, kurtosis

FS = 25
FEATURE_NAMES = [
    "fft_hr", "spec_purity", "spec_snr_db", "spec_entropy", "peak2_ratio", "acorr_peak", "acorr_lag_hr",
    "baseline_frac", "hf_frac", "skew", "kurt", "env_cv", "zero_cross_rate",
    "log_g_mean", "perf_idx", "log_ir_mean", "ir_perf_idx", "ir_green_corr",
    "motion_log_power", "acc_mean_mag", "acc_spec_overlap", "acc_hr_band_frac", "ppg_acc_coh",
]
_SOS = butter(3, [0.7, 3.5], btype="band", fs=FS, output="sos")


def _spec(x, nfft=2048):
    S = np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), n=nfft, axis=-1)) ** 2
    return S, np.fft.rfftfreq(nfft, 1 / FS) * 60


def ppg_features(green_z, ir_z, g_mean, g_std, ir_mean, ir_std):
    x = green_z.astype(np.float32); xb = sosfiltfilt(_SOS, x, axis=-1); xb = xb - xb.mean(-1, keepdims=True)
    S, f = _spec(xb); band = (f >= 40) & (f <= 180); Sb = S[:, band]; fb = f[band]
    k = Sb.argmax(1); hr = fb[k]; tot = Sb.sum(1) + 1e-12
    near = np.abs(fb[None] - hr[:, None]) <= 6.0; purity = (Sb * near).sum(1) / tot
    noise = (Sb * ~near).sum(1) / np.maximum((~near).sum(1), 1); snr = 10 * np.log10((Sb * near).sum(1) / np.maximum(near.sum(1), 1) / (noise + 1e-12) + 1e-12)
    p = Sb / tot[:, None]; ent = -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])
    far = np.abs(fb[None] - hr[:, None]) > 12.0; peak2 = (Sb * far).max(1) / (Sb.max(1) + 1e-12)
    # autocorrelation in the physiological lag range (HR 40-180 bpm -> lag 0.33-1.5 s)
    xa = xb - xb.mean(-1, keepdims=True); n = xa.shape[-1]
    A = np.fft.irfft(np.abs(np.fft.rfft(xa, n=2 * n, axis=-1)) ** 2, axis=-1)[:, :n]; A = A / (A[:, :1] + 1e-12)
    lo, hi = int(0.33 * FS), int(1.5 * FS); seg = A[:, lo:hi]; lag = seg.argmax(1) + lo; ac = seg.max(1)
    lag_hr = 60.0 * FS / lag
    # baseline wander on the unfiltered z-scored signal; high-frequency noise
    Sr, fr = _spec(x - x.mean(-1, keepdims=True)); tr = Sr.sum(1) + 1e-12
    base = Sr[:, fr / 60 < 0.5].sum(1) / tr; hf = Sr[:, fr / 60 > 4.0].sum(1) / tr
    # amplitude envelope variability on band-passed signal (1 s sub-windows)
    sub = xb[:, : (n // FS) * FS].reshape(len(xb), -1, FS).std(-1); env_cv = sub.std(1) / (sub.mean(1) + 1e-9)
    zc = (np.diff(np.signbit(xb).astype(np.int8), axis=-1) != 0).mean(-1)
    irb = sosfiltfilt(_SOS, ir_z.astype(np.float32), axis=-1)
    cc = (xb * irb).sum(-1) / (np.sqrt((xb ** 2).sum(-1) * (irb ** 2).sum(-1)) + 1e-12)
    F = dict(fft_hr=hr, spec_purity=purity, spec_snr_db=snr, spec_entropy=ent, peak2_ratio=peak2, acorr_peak=ac, acorr_lag_hr=lag_hr,
             baseline_frac=base, hf_frac=hf, skew=skew(xb, axis=-1), kurt=kurtosis(xb, axis=-1), env_cv=env_cv, zero_cross_rate=zc,
             log_g_mean=np.log(g_mean + 1), perf_idx=g_std / (g_mean + 1e-9), log_ir_mean=np.log(ir_mean + 1), ir_perf_idx=ir_std / (ir_mean + 1e-9),
             ir_green_corr=cc)
    return F, xb, hr


def motion_features(acc, ppg_bp, ppg_hr, motion_power, acc_mean_mag):
    """acc: (N,3,200) mean-removed accel @25 Hz. Returns motion feature dict (all derivable at inference)."""
    mag = np.sqrt((acc.astype(np.float32) ** 2).sum(1)); mag = mag - mag.mean(-1, keepdims=True)
    Sa, f = _spec(mag); band = (f >= 40) & (f <= 180); Sab = Sa[:, band]; fb = f[band]; ta = Sab.sum(1) + 1e-12
    ka = Sab.argmax(1); acc_peak = fb[ka]
    overlap = (np.abs(acc_peak - ppg_hr) <= 6.0).astype(np.float32) * (Sab.max(1) / ta)      # accel peak sits on the PPG HR peak
    near = np.abs(fb[None] - ppg_hr[:, None]) <= 6.0; hrband = (Sab * near).sum(1) / ta        # accel power fraction near PPG peak
    # magnitude-squared coherence proxy: correlation between band-passed PPG and band-passed accel magnitude
    ab = sosfiltfilt(_SOS, mag, axis=-1)
    coh = np.abs((ppg_bp * ab).sum(-1)) / (np.sqrt((ppg_bp ** 2).sum(-1) * (ab ** 2).sum(-1)) + 1e-12)
    return dict(motion_log_power=np.log10(motion_power + 1e-6), acc_mean_mag=acc_mean_mag, acc_spec_overlap=overlap, acc_hr_band_frac=hrband, ppg_acc_coh=coh)


def window_features(d):
    """d: dict from load_set (arrays N,S,...). Returns float32 array (N,S,len(FEATURE_NAMES))."""
    N, S = d["green_z"].shape[:2]; out = np.zeros((N, S, len(FEATURE_NAMES)), np.float32)
    for s in range(S):
        F, xb, hr = ppg_features(d["green_z"][:, s], d["ir_z"][:, s], d["g_mean"][:, s], d["g_std"][:, s], d["ir_mean"][:, s], d["ir_std"][:, s])
        F.update(motion_features(d["acc"][:, s], xb, hr, d["motion_power"][:, s], d["acc_mean_mag"][:, s]))
        for j, nme in enumerate(FEATURE_NAMES): out[:, s, j] = F[nme]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

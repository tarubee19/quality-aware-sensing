import numpy as np


def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def pearson(y, p):
    if len(y) < 2 or np.std(y) == 0 or np.std(p) == 0: return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def hr_metrics(y, p):
    return dict(mae=mae(y, p), rmse=rmse(y, p), r=pearson(y, p), n=int(len(y)))


def per_participant(y, p, pid):
    """Metrics per participant (the paper's protocol averages per held-out participant)."""
    pid = np.asarray(pid); rows = {}
    for u in np.unique(pid):
        m = pid == u; rows[str(u)] = hr_metrics(y[m], p[m])
    return rows


def participant_mean(rows, key="mae"):
    return float(np.nanmean([r[key] for r in rows.values()]))


def participant_bootstrap_ci(y, p, pid, stat="mae", n_boot=2000, seed=0, alpha=0.05):
    """Cluster bootstrap: resample participants with replacement, pool their windows, recompute the statistic.
    Participant is the unit of generalisation, so windows are NOT resampled independently."""
    rng = np.random.RandomState(seed); pid = np.asarray(pid); us = np.unique(pid)
    idx = {u: np.where(pid == u)[0] for u in us}
    f = dict(mae=mae, rmse=rmse, r=pearson)[stat]
    vals = []
    for _ in range(n_boot):
        s = rng.choice(us, len(us), replace=True)
        ii = np.concatenate([idx[u] for u in s]); vals.append(f(y[ii], p[ii]))
    vals = np.array(vals)
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def paired_participant_bootstrap(y, p_a, p_b, pid, n_boot=5000, seed=0):
    """Bootstrap of (MAE_a - MAE_b) over participants. Returns mean diff and 95% CI; negative => A better."""
    rng = np.random.RandomState(seed); pid = np.asarray(pid); us = np.unique(pid)
    idx = {u: np.where(pid == u)[0] for u in us}
    d = []
    for _ in range(n_boot):
        s = rng.choice(us, len(us), replace=True); ii = np.concatenate([idx[u] for u in s])
        d.append(mae(y[ii], p_a[ii]) - mae(y[ii], p_b[ii]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def risk_coverage(err, score):
    """score: larger = more uncertain. Returns coverage array and selective MAE at each coverage (keeps most confident)."""
    o = np.argsort(score); e = np.asarray(err)[o]
    cum = np.cumsum(e) / np.arange(1, len(e) + 1)
    cov = np.arange(1, len(e) + 1) / len(e)
    return cov, cum


def aurc(err, score):
    cov, risk = risk_coverage(err, score); return float(np.mean(risk))


def gaussian_calibration(y, mu, sigma, levels=np.linspace(0.05, 0.95, 19)):
    """Empirical coverage of central prediction intervals vs nominal (regression calibration)."""
    from scipy.stats import norm
    z = np.abs(y - mu) / np.maximum(sigma, 1e-6)
    emp = np.array([np.mean(z <= norm.ppf(0.5 + l / 2)) for l in levels])
    return levels, emp, float(np.mean(np.abs(emp - levels)))


def expected_calibration_error(prob, label, n_bins=10):
    prob = np.asarray(prob); label = np.asarray(label); bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for i in range(n_bins):
        m = (prob >= bins[i]) & (prob < bins[i + 1] if i < n_bins - 1 else prob <= 1)
        if m.any(): ece += m.mean() * abs(prob[m].mean() - label[m].mean())
    return float(ece)

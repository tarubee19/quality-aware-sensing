"""Participant-level sufficient statistics + cluster bootstrap with SHARED resamples (valid paired comparisons)."""
import numpy as np

COLS = ["n", "sae", "sse", "sy", "sp", "syy", "spp", "syp"]


def participant_stats(y, p, pid, order):
    """Return (P,8) matrix of sums for participants in `order`."""
    M = np.zeros((len(order), len(COLS)))
    for k, u in enumerate(order):
        m = pid == u; yy, pp = y[m].astype(np.float64), p[m].astype(np.float64); e = pp - yy
        M[k] = [m.sum(), np.abs(e).sum(), (e ** 2).sum(), yy.sum(), pp.sum(), (yy ** 2).sum(), (pp ** 2).sum(), (yy * pp).sum()]
    return M


def metrics_from_sums(S):
    """S: (...,8) summed stats -> dict of arrays mae, rmse, r (pooled over windows)."""
    n, sae, sse, sy, sp, syy, spp, syp = np.moveaxis(S, -1, 0)
    mae = sae / n; rmse = np.sqrt(sse / n)
    cov = syp / n - (sy / n) * (sp / n); vy = syy / n - (sy / n) ** 2; vp = spp / n - (sp / n) ** 2
    r = cov / np.sqrt(np.maximum(vy * vp, 1e-12))
    return dict(mae=mae, rmse=rmse, r=r)


def participant_mean_metrics(M):
    """Per-participant metrics then mean over participants (paper's convention)."""
    m = metrics_from_sums(M); return {k: float(np.nanmean(v)) for k, v in m.items()}


def make_resamples(n_participants, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randint(0, n_participants, size=(n_boot, n_participants))


def bootstrap_metric(M, idx, key="mae"):
    S = M[idx].sum(1); return metrics_from_sums(S)[key]          # (B,)


def ci(v, alpha=0.05): return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def paired_diff(MA, MB, idx, key="mae"):
    d = bootstrap_metric(MA, idx, key) - bootstrap_metric(MB, idx, key)
    lo, hi = ci(d); return float(d.mean()), lo, hi, float(np.mean(d < 0))

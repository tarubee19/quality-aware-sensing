"""Loading cached windows, cross-site alignment and participant-independent splits."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

SITES = ["Earring", "Ring", "Watch", "Necklace"]


def pid_num(p: str) -> int:
    return int(p[1:])


def available_participants(cache_root, sites=SITES):
    cache = Path(cache_root)
    out = []
    for p in sorted({f.name.split("_")[0] for f in cache.glob("P*_*.npz") if not f.name.endswith(".tmp.npz")}, key=pid_num):
        if all((cache / f"{p}_{s}.npz").exists() for s in sites):
            out.append(p)
    return out


def align_sites(t0_by_site: dict, tol_ms: int = 500):
    """Nearest-start-time alignment (same rule as the original paper, Appendix B.4).

    Reference = site with fewest windows. A reference window is kept only if every other site has a window whose
    t0 is within tol_ms. Returns {site: index array} of equal length. Matching is 1:1 per reference window; a
    window of another site may be matched by several reference windows only if timestamps collide (cannot with
    1 s stride and 500 ms tolerance unless sites are shifted by exactly 500 ms; duplicates are removed).
    """
    sites = list(t0_by_site)
    ref = min(sites, key=lambda s: len(t0_by_site[s]))
    t_ref = t0_by_site[ref]
    idx = {}
    ok = np.ones(len(t_ref), bool)
    for s in sites:
        t = t0_by_site[s]
        order = np.argsort(t); ts = t[order]
        pos = np.searchsorted(ts, t_ref)
        lo = np.clip(pos - 1, 0, len(ts) - 1); hi = np.clip(pos, 0, len(ts) - 1)
        best = np.where(np.abs(ts[lo] - t_ref) <= np.abs(ts[hi] - t_ref), lo, hi)
        d = np.abs(ts[best] - t_ref)
        ok &= d <= tol_ms
        idx[s] = order[best]
    out = {s: idx[s][ok] for s in sites}
    # drop duplicate matches (same window used twice in any site)
    first = np.ones(ok.sum(), bool)
    for s in sites:
        _, u = np.unique(out[s], return_index=True)
        m = np.zeros(len(out[s]), bool); m[u] = True; first &= m
    return {s: out[s][first] for s in sites}


def load_site(cache_root, pid, site, keys=None):
    z = np.load(Path(cache_root) / f"{pid}_{site}.npz")
    return {k: z[k] for k in (keys or z.files)}


def load_aligned(cache_root, pid, sites=SITES, tol_ms=500, keys=None):
    """Return dict key -> array (N, S, ...) for the common synchronized subset of one participant."""
    meta = {s: np.load(Path(cache_root) / f"{pid}_{s}.npz")["t0_ms"] for s in sites}
    idx = align_sites(meta, tol_ms)
    keys = None if keys is None else list(dict.fromkeys(list(keys) + ['t0_ms', 'hr']))
    per = [load_site(cache_root, pid, s, keys) for s in sites]
    out = {}
    for k in per[0]:
        out[k] = np.stack([p[k][idx[s]] for p, s in zip(per, sites)], 1)
    out["t0_ms"] = out["t0_ms"][:, 0]
    # reference HR: Polar-derived label is the same physical quantity for all sites; windows differ <=500 ms in start,
    # so use the label of the reference site (fewest windows) -> here sites[0]; keep all for transparency
    out["hr_sites"] = out["hr"]; out["hr"] = out["hr"][:, 0]
    return out


def make_folds(participants, n_folds=5, n_val=3, seed=0, n_windows=None):
    """Participant-grouped K-fold with a participant-level validation set inside each training partition.

    Returns list of dict(test=[...], val=[...], train=[...]). Guarantees disjointness (asserted).
    If n_windows (dict pid->count) is given, test groups are balanced greedily by window count.
    """
    rng = np.random.RandomState(seed)
    ps = list(participants)
    if n_windows:
        order = sorted(ps, key=lambda p: -n_windows[p]); groups = [[] for _ in range(n_folds)]; load = np.zeros(n_folds)
        for p in order:
            g = int(np.argmin(load)); groups[g].append(p); load[g] += n_windows[p]
    else:
        rng.shuffle(ps); groups = [ps[i::n_folds] for i in range(n_folds)]
    folds = []
    for k in range(n_folds):
        test = sorted(groups[k], key=pid_num)
        rest = [p for p in ps if p not in test]
        r2 = np.random.RandomState(seed + 1 + k); r2.shuffle(rest)
        val = sorted(rest[:n_val], key=pid_num); train = sorted(rest[n_val:], key=pid_num)
        assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
        folds.append(dict(fold=k, test=test, val=val, train=train))
    assert sorted(sum([f["test"] for f in folds], []), key=pid_num) == sorted(ps, key=pid_num)
    return folds


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)


def load_set(cache_root, pids, stride=1, sites=SITES, tol_ms=500, keys=("green_z", "ir_z", "acc", "g_mean", "g_std",
             "ir_mean", "ir_std", "motion_power", "acc_mean_mag", "hr", "n_peaks", "t0_ms"), offset=0):
    """Concatenate aligned windows of several participants; keeps every `stride`-th window per participant.
    Output arrays: (N, S, ...) per-site, `hr` (N,), `pid` (N,) of strings, `t0_ms` (N,)."""
    parts = []
    for p in pids:
        d = load_aligned(cache_root, p, sites, tol_ms, keys=list(keys))
        sel = np.arange(offset, len(d["hr"]), stride)
        d = {k: v[sel] for k, v in d.items()}; d["pid"] = np.array([p] * len(sel)); parts.append(d)
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}

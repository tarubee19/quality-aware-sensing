import numpy as np, torch, pytest
from src.data.dataset import align_sites, make_folds
from src.utils import metrics as M
from src.baselines.models import HRRegressor
from src.baselines.heuristics import fft_hr


def test_alignment_tolerance_and_equal_lengths():
    t = {"A": np.arange(0, 10000, 1000.0), "B": np.arange(300, 10300, 1000.0), "C": np.arange(0, 10000, 1000.0) + 700}
    idx = align_sites(t, 500)   # C is 700 ms off -> within 500 only via the neighbouring window (300 ms) -> kept
    lens = {len(v) for v in idx.values()}; assert len(lens) == 1 and lens.pop() > 0
    for s in idx: assert len(np.unique(idx[s])) == len(idx[s])
    t2 = {"A": np.arange(0, 5000, 1000.0), "B": np.arange(0, 5000, 1000.0) + 5000.0}
    assert all(len(v) == 0 for v in align_sites(t2, 500).values())


def test_folds_are_participant_disjoint_and_cover():
    ps = [f"P{i}" for i in range(1, 21)]
    folds = make_folds(ps, 5, 3, seed=0)
    allt = sum([f["test"] for f in folds], []); assert sorted(allt) == sorted(ps) and len(set(allt)) == 20
    for f in folds:
        assert not set(f["test"]) & set(f["train"]) and not set(f["val"]) & set(f["train"]) and not set(f["val"]) & set(f["test"])
        assert len(f["val"]) == 3 and len(f["train"]) == 20 - len(f["test"]) - 3


def test_metrics_known_values():
    y = np.array([60., 70., 80.]); p = np.array([62., 70., 77.])
    assert M.mae(y, p) == pytest.approx(5 / 3); assert M.rmse(y, p) == pytest.approx(np.sqrt(13 / 3))
    assert M.pearson(y, y) == pytest.approx(1.0)


def test_cluster_bootstrap_ci_contains_point_estimate():
    rng = np.random.RandomState(0); pid = np.repeat(np.arange(10), 50); y = rng.uniform(60, 120, 500)
    p = y + rng.randn(500) * 3
    lo, hi = M.participant_bootstrap_ci(y, p, pid, "mae", n_boot=300); assert lo <= M.mae(y, p) <= hi


def test_risk_coverage_monotone_when_score_is_oracle():
    e = np.random.RandomState(1).rand(1000); cov, risk = M.risk_coverage(e, e)
    assert risk[0] <= risk[-1] and np.all(np.diff(risk) >= -1e-12); assert M.aurc(e, e) < M.aurc(e, -e)


@pytest.mark.parametrize("bb", ["resnet", "dcl"])
def test_model_shapes(bb):
    for C in (1, 4):
        m = HRRegressor(bb, C); assert m(torch.randn(3, C, 200)).shape == (3,)
        m = HRRegressor(bb, C, hetero=True); assert m(torch.randn(3, C, 200)).shape == (3, 2)


def test_fft_hr_recovers_synthetic_rate():
    fs = 25; t = np.arange(200) / fs; x = np.sin(2 * np.pi * 1.5 * t)[None] + 0.05 * np.random.RandomState(0).randn(1, 200)
    hr, purity = fft_hr(x, fs); assert abs(hr[0] - 90) < 2 and purity[0] > 0.2


def test_resample_has_no_edge_transient_with_large_dc():
    from src.data.cache import build_one
    import tempfile, os
    fs = 100; tt = np.arange(800) / fs; x = 10000 + 50 * np.sin(2 * np.pi * 1.5 * tt)
    N = 4
    np.savez(os.path.join(tempfile.gettempdir(), "w.npz"), ppg_green=np.tile(x, (N, 1)), ppg_ir=np.tile(x, (N, 1)),
             accel_x=np.zeros((N, 800)), accel_y=np.zeros((N, 800)), accel_z=np.ones((N, 800)), hr_gt=np.full(N, 90.0),
             n_peaks=np.full(N, 12), t0_ms=np.arange(N) * 1000.0)
    out, st = build_one(__import__("pathlib").Path(tempfile.gettempdir()) / "w.npz")
    hr, pur = fft_hr(out["green_z"].astype(np.float32), 25)
    assert np.all(np.abs(hr - 90) < 2) and out["green_z"].shape == (N, 200)
    assert np.abs(out["green_z"].astype(float)).max() < 3.0   # sine z-score peaks at ~1.41; transient would be >> 3


def test_suffstats_match_direct_metrics_and_bootstrap_ci():
    from src.utils.stats import participant_stats, metrics_from_sums, make_resamples, bootstrap_metric, ci
    rng = np.random.RandomState(3); pid = np.repeat(np.arange(8), 200).astype(str); y = rng.uniform(60, 140, 1600); p = y + rng.randn(1600) * 4
    order = np.unique(pid); Mx = participant_stats(y, p, pid, order); m = metrics_from_sums(Mx.sum(0))
    assert m["mae"] == pytest.approx(M.mae(y, p)) and m["rmse"] == pytest.approx(M.rmse(y, p)) and m["r"] == pytest.approx(M.pearson(y, p))
    idx = make_resamples(8, 500); lo, hi = ci(bootstrap_metric(Mx, idx)); assert lo < m["mae"] < hi

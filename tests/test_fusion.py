import numpy as np, torch, pytest
from src.fusion.model import AdaptiveFusion, fusion_loss, site_dropout_mask
from src.quality.features import window_features, FEATURE_NAMES
from src.quality.labels import binary_labels, hr_error
from src.utils.metrics import gaussian_calibration

GATES = ["uniform", "qdirect", "emb", "quality", "emb+q", "q+motion", "emb+q+motion"]


def batch(B=6, S=4, mask=None):
    g = torch.Generator().manual_seed(0)
    return dict(x=torch.randn(B, S, 200, generator=g), acc=torch.randn(B, S, 3, 200, generator=g), q=torch.rand(B, S, generator=g).clamp(0.05, 1),
                mp=torch.randn(B, S, generator=g), mask=torch.ones(B, S) if mask is None else mask, qlab=torch.rand(B, S, generator=g).round())


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("unc", ["none", "decoupled", "joint"])
def test_output_shapes_and_weights_sum_to_one(gate, unc):
    m = AdaptiveFusion(4, gate=gate, uncertainty=unc).eval(); o = m(batch())
    assert o["mu"].shape == (6,) and o["w"].shape == (6, 4) and o["y_site"].shape == (6, 4)
    assert torch.allclose(o["w"].sum(1), torch.ones(6), atol=1e-5)
    assert ("logvar" in o) == (unc != "none")


@pytest.mark.parametrize("gate", GATES)
def test_missing_site_gets_zero_weight_and_cannot_influence_output(gate):
    mask = torch.ones(6, 4); mask[:, 2] = 0; b = batch(mask=mask)
    m = AdaptiveFusion(4, gate=gate, uncertainty="none").eval(); o1 = m(b)
    assert torch.all(o1["w"][:, 2] == 0)
    b2 = dict(b); b2["x"] = b["x"].clone(); b2["x"][:, 2] += 100.0; b2["acc"] = b["acc"].clone(); b2["acc"][:, 2] *= 50
    b2["q"] = b["q"].clone(); b2["q"][:, 2] = 0.01
    assert torch.allclose(m(b2)["mu"], o1["mu"], atol=1e-4)      # corrupting the unavailable stream changes nothing


def test_site_dropout_keeps_at_least_one_site():
    m = site_dropout_mask(10000, 4, 0.9, torch.device("cpu")); assert m.sum(1).min() >= 1


def test_loss_finite_and_decoupled_nll_does_not_move_mean_head():
    m = AdaptiveFusion(4, gate="emb+q+motion", uncertainty="decoupled"); b = batch(); y = torch.full((6,), 90.0)
    o = m(b); assert torch.isfinite(fusion_loss(o, y, b, dict(unc="decoupled")))
    nll = (0.5 * (o["logvar"] + (y - o["mu"].detach()) ** 2 / torch.exp(o["logvar"]))).mean()      # NLL term in isolation
    g = torch.autograd.grad(nll, list(m.head.parameters()) + list(m.var_head.parameters()), allow_unused=True)
    assert all(x is None or float(x.abs().sum()) == 0 for x in g[:len(list(m.head.parameters()))])   # mean head untouched
    assert any(x is not None and float(x.abs().sum()) > 0 for x in g[len(list(m.head.parameters())):])


def test_checkpoint_roundtrip_is_exact(tmp_path):
    m = AdaptiveFusion(4, gate="emb+q+motion", uncertainty="decoupled").eval(); b = batch(); torch.save(m.state_dict(), tmp_path / "c.pt")
    m2 = AdaptiveFusion(4, gate="emb+q+motion", uncertainty="decoupled").eval(); m2.load_state_dict(torch.load(tmp_path / "c.pt"))
    assert torch.equal(m(b)["mu"], m2(b)["mu"])


def test_quality_features_shape_and_finite():
    rng = np.random.RandomState(0); t = np.arange(200) / 25
    green = np.sin(2 * np.pi * 1.4 * t)[None, None] * np.ones((5, 4, 1)) + 0.1 * rng.randn(5, 4, 200)
    d = dict(green_z=green.astype(np.float16), ir_z=green.astype(np.float16), acc=rng.randn(5, 4, 3, 200).astype(np.float16),
             g_mean=np.full((5, 4), 2e4, np.float32), g_std=np.full((5, 4), 300, np.float32), ir_mean=np.full((5, 4), 3e4, np.float32),
             ir_std=np.full((5, 4), 200, np.float32), motion_power=np.full((5, 4), 0.1, np.float32), acc_mean_mag=np.ones((5, 4), np.float32))
    F = window_features(d); assert F.shape == (5, 4, len(FEATURE_NAMES)) and np.isfinite(F).all()
    assert np.all(np.abs(F[:, :, 0] - 84) < 3)   # 1.4 Hz = 84 bpm


def test_quality_labels_threshold_monotone_and_ecg_not_a_feature():
    err = np.array([[1.0, 4.0, 9.0, 30.0]]); assert binary_labels(err, 2.5).sum() < binary_labels(err, 5).sum() < binary_labels(err, 10).sum()
    assert not any("ecg" in n or n == "hr" for n in __import__("src.quality.features", fromlist=["x"]).FEATURE_NAMES)


def test_gaussian_calibration_of_correct_sigma_is_small():
    rng = np.random.RandomState(0); sig = rng.uniform(1, 5, 20000); y = rng.randn(20000) * sig
    _, _, e = gaussian_calibration(y, np.zeros_like(y), sig); assert e < 0.02
    _, _, e2 = gaussian_calibration(y, np.zeros_like(y), sig * 0.4); assert e2 > 0.1

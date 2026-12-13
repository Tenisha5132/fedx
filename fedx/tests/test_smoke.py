import numpy as np
from fedx import FedXConfig, FedXSimulation, make_synthetic, prepare_splits
from fedx.privacy import analytic_gaussian_sigma, mask_updates, clip_rows
from fedx.weighting import adaptive_alpha


def test_sigma_monotone():
    assert analytic_gaussian_sigma(0.5, 1e-5) > analytic_gaussian_sigma(1.1, 1e-5) > analytic_gaussian_sigma(2.0, 1e-5)


def test_secure_agg_cancels():
    arrs = {i: np.random.default_rng(i).normal(size=(50, 6)) for i in range(5)}
    masked = mask_updates(arrs, 1, 0)
    assert np.allclose(sum(masked.values()), sum(arrs.values()))
    assert not np.allclose(masked[0], arrs[0])


def test_alpha_sums_to_one():
    a = adaptive_alpha({"xgb": (0.9, 0.8, 0.5), "lgb": (0.95, 0.85, 0.6)})
    assert abs(sum(a.values()) - 1) < 1e-12


def test_clip():
    assert np.linalg.norm(clip_rows(np.ones((3, 9)) * 5, 1.0), axis=1).max() <= 1 + 1e-9


def test_end_to_end_tiny():
    cfg = FedXConfig(n_clients=4, n_rsus=2, rounds=2, trees_per_round=3, n_ref=1500, n_jobs=1)
    X, y, names, feats = make_synthetic(8000, 0)
    sim = FedXSimulation(cfg, prepare_splits(X, y, cfg, names, feats))
    res = sim.run()
    assert len(res["history"]) == 2 and 0 <= res["final"]["accuracy"] <= 1
    assert abs(sum(res["final"]["alpha_global"].values()) - 1) < 1e-9

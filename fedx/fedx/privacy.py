"""Gaussian DP calibration, clipping, and a *simulated* pairwise-mask secure aggregation."""
import numpy as np
from scipy.stats import norm


def analytic_gaussian_sigma(epsilon: float, delta: float, sensitivity: float = 1.0) -> float:
    """Smallest sigma s.t. the Gaussian mechanism is (epsilon, delta)-DP
    (analytic calibration of Balle & Wang, ICML 2018; valid for epsilon > 1 too)."""
    def delta_of(sigma):
        a, b = sensitivity / (2 * sigma), epsilon * sigma / sensitivity
        return norm.cdf(a - b) - np.exp(epsilon) * norm.cdf(-a - b)
    lo, hi = 1e-6, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if delta_of(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def clip_rows(A: np.ndarray, c: float) -> np.ndarray:
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A * np.minimum(1.0, c / np.maximum(n, 1e-12))


def mask_updates(arrays: dict, round_idx: int, seed: int, scale: float = 10.0) -> dict:
    """Pairwise additive masks that cancel in the sum over the given clients.
    Simulation only: no key agreement, no dropout recovery. Masks are drawn among the
    clients that actually participate, which a real protocol (Bonawitz et al.) cannot assume."""
    ids = sorted(arrays)
    out = {i: arrays[i].astype("float64").copy() for i in ids}
    for a, i in enumerate(ids):
        for j in ids[a + 1:]:
            m = np.random.default_rng([seed, round_idx, i, j]).normal(0, scale, out[i].shape)
            out[i] += m
            out[j] -= m
    return out

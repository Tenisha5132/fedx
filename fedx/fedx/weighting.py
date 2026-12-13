"""Adaptive ensemble weighting (paper Eq. 2-5)."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score


def confidence(y_true, y_pred) -> float:
    """Eq. 3, C: fraction of correct predictions (the paper defines it as accuracy)."""
    return float(accuracy_score(y_true, y_pred))


def precision(y_true, y_pred) -> float:
    """Eq. 3, P: the paper writes binary TP/(TP+FP); macro average is used for K classes."""
    return float(precision_score(y_true, y_pred, average="macro", zero_division=0))


def resource_factor(u_cpu: float, u_power: float, lam_c: float = 1.0, lam_p: float = 1.0) -> float:
    """Eq. 4: R = 1 / (1 + lam_c*U_cpu + lam_p*U_power)."""
    return 1.0 / (1.0 + lam_c * u_cpu + lam_p * u_power)


def adaptive_alpha(metrics: dict) -> dict:
    """Eq. 5: alpha_m = C*P*R / sum_n C*P*R.  metrics: {name: (C, P, R)}."""
    raw = {m: c * p * r for m, (c, p, r) in metrics.items()}
    s = sum(raw.values())
    if s <= 0:
        return {m: 1.0 / len(raw) for m in raw}
    return {m: v / s for m, v in raw.items()}


def static_alpha(names) -> dict:
    return {m: 1.0 / len(names) for m in names}


def ema_alpha(old: dict, new: dict, momentum: float) -> dict:
    if momentum <= 0 or old is None:
        return new
    mixed = {m: momentum * old[m] + (1 - momentum) * new[m] for m in new}
    s = sum(mixed.values())
    return {m: v / s for m, v in mixed.items()}

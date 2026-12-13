"""Federated SHAP (global) and LIME (local) explanations."""
import numpy as np
import shap

from .privacy import clip_rows, mask_updates


def _mean_abs_shap(booster, X) -> np.ndarray:
    sv = shap.TreeExplainer(booster).shap_values(X)
    if isinstance(sv, list):                       # older shap: list of (n, d) per class
        arr = np.mean([np.abs(s) for s in sv], axis=0)
    else:
        arr = np.abs(sv)
        if arr.ndim == 3:                          # (n, d, K) in shap >= 0.45; (K, n, d) in some versions
            arr = arr.mean(axis=2) if arr.shape[0] == len(X) else arr.mean(axis=0)
    return arr.mean(axis=0)


def local_shap_importance(client, n_samples: int = 300, seed: int = 0) -> np.ndarray:
    """Client-side: alpha-weighted mean |SHAP| per feature, L1-normalised. Raw data stays local."""
    rng = np.random.default_rng(seed + client.id)
    X = client.Xtr[rng.choice(len(client.Xtr), min(n_samples, len(client.Xtr)), replace=False)]
    v = sum(client.alpha[m] * _mean_abs_shap(b.model, X) for m, b in client.models.items())
    return v / max(v.sum(), 1e-12)


def federated_shap_importance(clients, cfg, weights=None, dp: bool = False, sigma: float = 0.0, seed: int = 0):
    """Aggregate per-client attribution vectors at the RSU/cloud.
    dp=False by default: with d=9 features and sigma calibrated for (eps~1, delta=1e-5) the noise
    swamps the signal at K=10 clients (see README). Turn on to study that trade-off."""
    rng = np.random.default_rng(seed)
    K = len(clients)
    w = np.ones(K) / K if weights is None else np.asarray(weights, float) / np.sum(weights)
    vecs = {c.id: local_shap_importance(c, seed=seed) for c in clients}
    sent = {}
    for c, wk in zip(clients, w):
        v = clip_rows(vecs[c.id][None, :], cfg.clip_norm)[0]
        if dp:
            v = v + rng.normal(0, sigma, v.shape)
        sent[c.id] = wk * v
    if cfg.use_secure_agg:
        sent = mask_updates(sent, round_idx=10_000, seed=cfg.seed)
    return sum(sent.values()), vecs


def lime_explain(predict_fn, X_background, x, feature_names, class_names, num_features=5, seed=0) -> dict:
    """Local LIME explanation of one alert for the top predicted class."""
    from lime.lime_tabular import LimeTabularExplainer
    ex = LimeTabularExplainer(np.asarray(X_background), feature_names=list(feature_names),
                              class_names=list(class_names), mode="classification",
                              discretize_continuous=True, random_state=seed)
    e = ex.explain_instance(np.asarray(x), predict_fn, num_features=num_features, top_labels=1)
    lbl = int(e.available_labels()[0])
    return dict(label=lbl, label_name=class_names[lbl],
                prob=float(predict_fn(np.asarray(x)[None, :])[0, lbl]), weights=e.as_list(label=lbl))

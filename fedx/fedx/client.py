"""A vehicle/edge client: trains XGBoost + LightGBM locally, computes adaptive weights
(Eq. 2-5) and produces the update that is sent to its RSU."""
import time
from dataclasses import dataclass

import numpy as np
import psutil

from .boosters import Booster
from .weighting import (adaptive_alpha, confidence, ema_alpha, precision,
                        resource_factor, static_alpha)


@dataclass
class ClientUpdate:
    client_id: int
    n: int
    update: np.ndarray      # (n_ref, K) alpha-weighted class probabilities on the reference set
    score: float            # ensemble validation accuracy * macro precision
    alpha: dict
    metrics: dict


class Client:
    def __init__(self, cid, X, y, n_classes, cfg):
        self.id, self.K, self.cfg = cid, n_classes, cfg
        rng = np.random.default_rng(cfg.seed + 1000 + cid)
        perm = rng.permutation(len(y))
        nv = max(1, int(len(y) * cfg.local_val_fraction))
        self.Xval, self.yval = X[perm[:nv]], y[perm[:nv]]
        self.Xtr, self.ytr = X[perm[nv:]], y[perm[nv:]]
        self.n = len(self.ytr)
        self.models = {}
        if cfg.use_xgb:
            self.models["xgb"] = Booster("xgb", n_classes, cfg, seed=cfg.seed + cid)
        if cfg.use_lgb:
            self.models["lgb"] = Booster("lgb", n_classes, cfg, seed=cfg.seed + cid)
        assert self.models, "enable at least one of use_xgb / use_lgb"
        self.alpha = static_alpha(list(self.models))
        self.last_score = 1.0

    def _combine(self, probs: dict) -> np.ndarray:
        return sum(self.alpha[m] * p for m, p in probs.items())

    def predict_proba(self, X) -> np.ndarray:
        return self._combine({m: b.predict_proba(X) for m, b in self.models.items()})

    def local_round(self, X_ref) -> ClientUpdate:
        cfg, proc = self.cfg, psutil.Process()
        ncpu = psutil.cpu_count() or 1
        stats = {}
        for name, b in self.models.items():
            c0 = proc.cpu_times(); t0 = time.perf_counter()
            b.fit_round(self.Xtr, self.ytr, cfg.trees_per_round)
            wall = time.perf_counter() - t0
            c1 = proc.cpu_times()
            stats[name] = dict(cpu=(c1.user + c1.system) - (c0.user + c0.system), wall=wall)
        tot_cpu = sum(s["cpu"] for s in stats.values()) or 1e-9

        metrics = {}
        for name, b in self.models.items():
            pred = b.predict_proba(self.Xval).argmax(1)
            # Resource utilisation PROXIES (clients are simulated in one process):
            # U_cpu = cpu-seconds / wall-seconds / #cores; U_power = this model's share of cpu-seconds.
            u_cpu = min(1.0, stats[name]["cpu"] / max(stats[name]["wall"], 1e-9) / ncpu)
            u_pow = stats[name]["cpu"] / tot_cpu
            R = resource_factor(u_cpu, u_pow, cfg.lambda_cpu, cfg.lambda_power)
            metrics[name] = (confidence(self.yval, pred), precision(self.yval, pred), R)

        new = adaptive_alpha(metrics) if cfg.weighting == "adaptive" else static_alpha(list(self.models))
        self.alpha = ema_alpha(self.alpha, new, cfg.alpha_momentum)

        pv = self.predict_proba(self.Xval).argmax(1)
        self.last_score = confidence(self.yval, pv) * precision(self.yval, pv)
        return ClientUpdate(self.id, self.n, self.predict_proba(X_ref), self.last_score,
                            dict(self.alpha), metrics)

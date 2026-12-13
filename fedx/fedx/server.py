"""Hierarchical simulation: clients -> RSU (secure aggregation) -> cloud (global model).

Aggregation design (IMPORTANT, see README): tree ensembles cannot be parameter-averaged,
so each client's "update" is its alpha-weighted class-probability output on a shared,
unlabeled reference set. The cloud aggregates these (clip -> Gaussian noise -> mask -> sum),
turns the consensus into pseudo-labels, and grows a global XGBoost+LightGBM on the reference
set (federated distillation).
"""
import numpy as np

from .boosters import Booster
from .client import Client
from .metrics import evaluate
from .privacy import analytic_gaussian_sigma, clip_rows, mask_updates
from .weighting import static_alpha


class FedXSimulation:
    def __init__(self, cfg, splits):
        self.cfg, self.s = cfg, splits
        self.rng = np.random.default_rng(cfg.seed)
        self.noise_rng = np.random.default_rng(cfg.seed + 7)
        self.clients = [Client(k, X, y, splits.n_classes, cfg)
                        for k, (X, y) in enumerate(zip(splits.client_X, splits.client_y))]
        self.gmodels = {}
        if cfg.use_xgb:
            self.gmodels["xgb"] = Booster("xgb", splits.n_classes, cfg, seed=cfg.seed)
        if cfg.use_lgb:
            self.gmodels["lgb"] = Booster("lgb", splits.n_classes, cfg, seed=cfg.seed)
        self.galpha = static_alpha(list(self.gmodels))
        self.sigma = 0.0
        if cfg.use_dp:
            self.sigma = cfg.sigma_override if cfg.sigma_override is not None else \
                analytic_gaussian_sigma(cfg.epsilon, cfg.delta, cfg.clip_norm)

    # ---- global model ----
    def predict_proba(self, X):
        return sum(self.galpha[m] * b.predict_proba(X) for m, b in self.gmodels.items())

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def _client_weights(self, ups):
        mode = self.cfg.client_weighting
        w = np.array([u.score if mode == "score" else (u.n if mode == "size" else 1.0) for u in ups], float)
        return w / w.sum()

    # ---- one communication round ----
    def run_round(self, t: int) -> dict:
        cfg, s = self.cfg, self.s
        active = [c for c in self.clients if self.rng.random() >= cfg.dropout_prob]
        if len(active) < 2:
            active = [self.clients[i] for i in self.rng.choice(len(self.clients), 2, replace=False)]
        ups = [c.local_round(s.X_ref) for c in active]
        w = self._client_weights(ups)

        sent = {}
        for u, wk in zip(ups, w):
            a = clip_rows(u.update, cfg.clip_norm)
            if cfg.use_dp:
                a = a + self.noise_rng.normal(0.0, self.sigma, a.shape)
            sent[u.client_id] = wk * a

        rsu_sums = []
        for r in range(cfg.n_rsus):
            group = {i: v for i, v in sent.items() if i % cfg.n_rsus == r}
            if not group:
                continue
            if cfg.use_secure_agg:
                group = mask_updates(group, t, cfg.seed)
            rsu_sums.append(sum(group.values()))
        agg = np.clip(sum(rsu_sums), 0.0, None)
        pseudo = agg.argmax(1)

        for b in self.gmodels.values():
            b.fit_round(s.X_ref, pseudo, cfg.trees_per_round)
        self.galpha = {m: float(sum(wk * u.alpha.get(m, 0.0) for u, wk in zip(ups, w))) for m in self.gmodels}
        z = sum(self.galpha.values()) or 1.0
        self.galpha = {m: v / z for m, v in self.galpha.items()}

        rec = evaluate(s.y_test, self.predict(s.X_test))
        rec.update(round=t, n_active=len(active),
                   pseudo_label_acc=float((pseudo == s.y_ref).mean()),   # diagnostic only
                   bytes_per_client=int(ups[0].update.size * 4),         # float32 payload
                   alpha_global=dict(self.galpha))
        return rec

    def run(self) -> dict:
        history = [self.run_round(t) for t in range(1, self.cfg.rounds + 1)]
        # diagnostic upper reference: noise-free weighted ensemble of the client models themselves
        w = np.array([c.last_score for c in self.clients]); w = w / w.sum()
        p = sum(wk * c.predict_proba(self.s.X_test) for wk, c in zip(w, self.clients))
        return dict(history=history, final=history[-1],
                    client_ensemble=evaluate(self.s.y_test, p.argmax(1)),
                    sigma=self.sigma, config=self.cfg.to_dict())

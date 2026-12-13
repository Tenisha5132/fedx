"""Thin warm-startable wrappers over native XGBoost / LightGBM APIs.

Native APIs (not the sklearn wrappers) are used because under non-IID partitions
a client may be missing some classes; num_class is fixed explicitly.
"""
import numpy as np
import xgboost as xgb
import lightgbm as lgb


class Booster:
    def __init__(self, kind: str, n_classes: int, cfg, seed: int = 0):
        assert kind in ("xgb", "lgb")
        self.kind, self.K, self.cfg, self.seed = kind, n_classes, cfg, seed
        self.model = None

    def fit_round(self, X, y, n_trees: int):
        """Continue boosting for n_trees additional trees (warm start)."""
        c = self.cfg
        if self.kind == "xgb":
            params = dict(objective="multi:softprob", num_class=self.K, eta=c.learning_rate,
                          max_depth=c.xgb_max_depth, tree_method="hist", nthread=c.n_jobs,
                          seed=self.seed, verbosity=0)
            self.model = xgb.train(params, xgb.DMatrix(X, label=y), n_trees, xgb_model=self.model)
        else:
            params = dict(objective="multiclass", num_class=self.K, learning_rate=c.learning_rate,
                          max_depth=c.lgb_max_depth, num_leaves=c.lgb_num_leaves, min_child_samples=10,
                          num_threads=c.n_jobs, seed=self.seed, verbose=-1)
            self.model = lgb.train(params, lgb.Dataset(X, label=y), n_trees, init_model=self.model)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.kind == "xgb":
            p = self.model.predict(xgb.DMatrix(X))
        else:
            p = self.model.predict(X)
        return np.asarray(p, dtype="float64").reshape(len(X), self.K)

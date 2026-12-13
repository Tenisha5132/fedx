from dataclasses import dataclass, asdict


@dataclass
class FedXConfig:
    # --- reproducibility / topology (paper Sec. 5.2) ---
    seed: int = 42
    n_clients: int = 10
    n_rsus: int = 3
    dirichlet_alpha: float = 0.5      # non-IID partition concentration
    test_size: float = 0.2
    n_ref: int = 20000                # server-held UNLABELED reference set (see README)
    local_val_fraction: float = 0.2   # per-client validation split for C, P metrics

    # --- boosting (paper Table 4) ---
    rounds: int = 30
    trees_per_round: int = 10         # stands in for "5 local epochs" (boosting has no epochs)
    learning_rate: float = 0.05
    xgb_max_depth: int = 8
    lgb_max_depth: int = 10
    lgb_num_leaves: int = 63
    n_jobs: int = 2
    use_xgb: bool = True              # set one False for single-model ablations
    use_lgb: bool = True

    # --- adaptive weighting (paper Eq. 2-5) ---
    weighting: str = "adaptive"       # "adaptive" | "static"
    alpha_momentum: float = 0.0       # 0 = Eq. 5 exactly as written (memoryless); >0 = EMA over rounds
    lambda_cpu: float = 1.0           # Eq. 4
    lambda_power: float = 1.0
    client_weighting: str = "score"   # how RSUs weight clients: "score" | "size" | "uniform"

    # --- privacy (paper Sec. 3.6) ---
    use_dp: bool = True
    epsilon: float = 1.1
    delta: float = 1e-5
    clip_norm: float = 1.0
    sigma_override: float = None      # set to bypass calibration (exploration only)
    use_secure_agg: bool = True       # simulation of pairwise-mask SA, NOT cryptographically secure

    # --- asynchrony (paper Sec. 3.4) ---
    dropout_prob: float = 0.0         # prob. a client misses a round (timeout tau)

    def to_dict(self):
        return asdict(self)

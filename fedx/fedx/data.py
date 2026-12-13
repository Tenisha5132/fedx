"""Data loading, synthetic stand-in data, and non-IID partitioning."""
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

FEATURES = ["ID"] + [f"DATA_{i}" for i in range(8)]


def _to_num(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.isna().any():  # hex-encoded CAN fields
        num = s.map(lambda v: int(str(v), 16))
    return num.astype("float32")


def load_cic_iov2024(path, target: str = "specific_class"):
    """Load CICIoV2024 CSV file(s) (a file or a directory of CSVs).

    Returns X (n,9) float32, y (n,) int, class_names, feature_names.
    Download from https://www.unb.ca/cic/datasets/iov-dataset-2024.html
    """
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {path}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    X = np.column_stack([_to_num(df[c]).to_numpy() for c in FEATURES])
    labels = df[target].astype(str).str.strip().str.upper()
    class_names = sorted(labels.unique())
    y = labels.map({c: i for i, c in enumerate(class_names)}).to_numpy()
    return X.astype("float32"), y.astype("int64"), class_names, list(FEATURES)


def make_synthetic(n: int = 30000, seed: int = 0):
    """Synthetic 9-feature, 6-class imbalanced data. ONLY for wiring/smoke tests;
    numbers obtained on it say nothing about CICIoV2024."""
    X, y = make_classification(
        n_samples=n, n_features=9, n_informative=6, n_redundant=1, n_classes=6,
        n_clusters_per_class=1, weights=[0.7, 0.1, 0.07, 0.05, 0.05, 0.03],
        class_sep=1.5, random_state=seed)
    names = ["BENIGN", "DOS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]
    return X.astype("float32"), y.astype("int64"), names, list(FEATURES)


def dirichlet_partition(y, n_clients, alpha, rng, min_size=30, max_tries=200):
    classes = np.unique(y)
    for _ in range(max_tries):
        idx = [[] for _ in range(n_clients)]
        for c in classes:
            ids = np.where(y == c)[0]
            rng.shuffle(ids)
            p = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)):
                idx[k] += part.tolist()
        if min(len(i) for i in idx) >= min_size:
            break
    else:
        raise RuntimeError("could not produce a Dirichlet partition with min_size; raise alpha or n")
    return [np.array(sorted(i)) for i in idx]


@dataclass
class Splits:
    client_X: List[np.ndarray]
    client_y: List[np.ndarray]
    X_ref: np.ndarray          # unlabeled at the server
    y_ref: np.ndarray          # kept for diagnostics only; never used in training
    X_test: np.ndarray
    y_test: np.ndarray
    n_classes: int
    class_names: list
    feature_names: list


def prepare_splits(X, y, cfg, class_names=None, feature_names=None) -> Splits:
    rng = np.random.default_rng(cfg.seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed)
    n_ref = min(cfg.n_ref, int(0.25 * len(ytr)))
    Xc, Xref, yc, yref = train_test_split(Xtr, ytr, test_size=n_ref, stratify=ytr, random_state=cfg.seed)
    parts = dirichlet_partition(yc, cfg.n_clients, cfg.dirichlet_alpha, rng)
    K = int(y.max()) + 1
    return Splits([Xc[p] for p in parts], [yc[p] for p in parts], Xref, yref, Xte, yte, K,
                  class_names or [str(i) for i in range(K)],
                  feature_names or [f"f{i}" for i in range(X.shape[1])])

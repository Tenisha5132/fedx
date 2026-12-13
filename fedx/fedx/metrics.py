import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score


def evaluate(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), precision_macro=float(p),
                recall_macro=float(r), f1_macro=float(f),
                f1_weighted=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)))


def inference_ms_per_sample(predict_fn, X, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        predict_fn(X)
        best = min(best, time.perf_counter() - t)
    return 1000.0 * best / len(X)

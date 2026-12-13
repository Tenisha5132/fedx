"""Run FedX experiments: main model, baselines, ablations, epsilon sweep, explanations.

  python scripts/run_experiment.py --data synthetic --quick                # wiring check only
  python scripts/run_experiment.py --data /path/to/CICIoV2024 --out results
"""
import argparse, copy, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedx import FedXConfig, FedXSimulation, load_cic_iov2024, make_synthetic, prepare_splits
from fedx.boosters import Booster
from fedx.explain import federated_shap_importance, lime_explain
from fedx.metrics import evaluate, inference_ms_per_sample


def run_fedx(cfg, splits):
    sim = FedXSimulation(cfg, splits)
    res = sim.run()
    return sim, res


def centralized(cfg, splits, kinds):
    """Pooled labeled client data -> one model (the 'central' rows of Table 6)."""
    X = np.concatenate(splits.client_X); y = np.concatenate(splits.client_y)
    total = cfg.rounds * cfg.trees_per_round
    probs = {}
    for k in kinds:
        b = Booster(k, splits.n_classes, cfg, seed=cfg.seed).fit_round(X, y, total)
        probs[k] = b.predict_proba(splits.X_test)
    p = sum(probs.values()) / len(probs)
    return evaluate(splits.y_test, p.argmax(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="few rounds / small data")
    ap.add_argument("--rounds", type=int); ap.add_argument("--clients", type=int)
    ap.add_argument("--epsilon", type=float)
    ap.add_argument("--eps-grid", type=float, nargs="*", default=[0.5, 0.7, 1.1, 1.5, 2.0])
    ap.add_argument("--skip", nargs="*", default=[], choices=["baselines", "ablation", "eps", "explain"])
    a = ap.parse_args()

    cfg = FedXConfig()
    if a.quick:
        cfg.rounds, cfg.n_ref, cfg.trees_per_round = 5, 3000, 5
    if a.rounds: cfg.rounds = a.rounds
    if a.clients: cfg.n_clients = a.clients
    if a.epsilon: cfg.epsilon = a.epsilon

    if a.data == "synthetic":
        X, y, names, feats = make_synthetic(12000 if a.quick else 60000, cfg.seed)
        print("!! SYNTHETIC data: results validate wiring only, not the paper's claims.")
    else:
        X, y, names, feats = load_cic_iov2024(a.data)
    splits = prepare_splits(X, y, cfg, names, feats)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []

    sim, res = run_fedx(cfg, splits)
    rows.append(dict(name="FedX (full)", **res["final"], sigma=res["sigma"]))
    rows.append(dict(name="Client ensemble (no DP, diagnostic)", **res["client_ensemble"]))
    pd.DataFrame(res["history"]).drop(columns=["alpha_global"]).to_csv(out / "history_fedx.csv", index=False)
    rows[0]["inference_ms"] = inference_ms_per_sample(sim.predict_proba, splits.X_test[:2000])

    if "baselines" not in a.skip:
        for nm, kinds in [("XGBoost (central)", ["xgb"]), ("LightGBM (central)", ["lgb"]),
                          ("Hybrid (central)", ["xgb", "lgb"])]:
            rows.append(dict(name=nm, **centralized(cfg, splits, kinds)))

    if "ablation" not in a.skip:
        for nm, patch in [("- adaptive weighting (static)", dict(weighting="static")),
                          ("- LightGBM (XGBoost only)", dict(use_lgb=False)),
                          ("- XGBoost (LightGBM only)", dict(use_xgb=False)),
                          ("- differential privacy", dict(use_dp=False))]:
            c = copy.deepcopy(cfg)
            for k, v in patch.items(): setattr(c, k, v)
            _, r = run_fedx(c, splits)
            rows.append(dict(name=nm, **r["final"], sigma=r["sigma"]))

    if "eps" not in a.skip:
        eps_rows = []
        for e in a.eps_grid:
            c = copy.deepcopy(cfg); c.epsilon = e
            _, r = run_fedx(c, splits)
            eps_rows.append(dict(epsilon=e, sigma=r["sigma"], **r["final"]))
        pd.DataFrame(eps_rows).drop(columns=["alpha_global"]).to_csv(out / "epsilon_sweep.csv", index=False)

    df = pd.DataFrame(rows).drop(columns=["alpha_global"], errors="ignore")
    df.to_csv(out / "summary.csv", index=False)
    print(df[["name", "accuracy", "f1_macro", "f1_weighted"]].round(4).to_string(index=False))

    if "explain" not in a.skip:
        imp, _ = federated_shap_importance(sim.clients, cfg, dp=False)
        shap_out = dict(zip(splits.feature_names, map(float, imp)))
        limes = []
        rng = np.random.default_rng(cfg.seed)
        for k in range(splits.n_classes):
            idx = np.where(splits.y_test == k)[0]
            if len(idx) == 0: continue
            x = splits.X_test[rng.choice(idx)]
            limes.append(lime_explain(sim.predict_proba, splits.X_ref[:2000], x, splits.feature_names,
                                      splits.class_names, seed=cfg.seed))
        json.dump(dict(shap_global=shap_out, lime=limes), open(out / "explanations.json", "w"), indent=2)
        print("global SHAP importance:", {k: round(v, 3) for k, v in shap_out.items()})

    json.dump(dict(config=cfg.to_dict(), sigma=res["sigma"]), open(out / "config.json", "w"), indent=2)
    print(f"saved to {out.resolve()}")


if __name__ == "__main__":
    main()

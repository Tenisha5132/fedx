# FedX — federated explainable XGBoost+LightGBM IDS (research code)

Implementation of the design in *"FedX: Privacy-Preserving Explainable Federated Ensemble*  
*IDS for Edge-Enabled IoV"* (Nedungadi, Sankaran, Achuthan; Big Data Cogn. Comput. 2026).

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests                                              # ~2 s
python scripts/run_experiment.py --data synthetic --quick    # wiring check, ~30 s
python scripts/run_experiment.py --data /path/to/CICIoV2024 --out results
```

CICIoV2024: https://www.unb.ca/cic/datasets/iov-dataset-2024.html (columns `ID, DATA_0..DATA_7, label, category, specific_class`; target = `specific_class`, 6 classes).

Outputs in `results/`: `summary.csv` (FedX, baselines, ablations), `history_fedx.csv` (per round),
`epsilon_sweep.csv`, `explanations.json` (federated SHAP + LIME), `config.json`.

## Layout

| File | Paper section | Content |
|---|---|---|
| `fedx/config.py` | Table 4, Sec. 5.2 | All hyperparameters (`FedXConfig`) |
| `fedx/data.py` | Sec. 5.1-5.2 | CICIoV2024 loader, Dirichlet(0.5) non-IID split, synthetic stand-in |
| `fedx/boosters.py` | Sec. 3.2 | Warm-startable XGBoost / LightGBM (native APIs) |
| `fedx/weighting.py` | Eq. 2-5 | Confidence, precision, resource factor, adaptive alpha |
| `fedx/client.py` | Sec. 3.2-3.3 | Local training, per-round alpha, update generation |
| `fedx/privacy.py` | Sec. 3.6 | Analytic Gaussian calibration, clipping, simulated secure aggregation |
| `fedx/server.py` | Sec. 3.1, 3.4 | Vehicle -> RSU -> cloud rounds, dropout/timeout, global model |
| `fedx/explain.py` | Sec. 3.5, 6.4 | Federated SHAP importance, LIME per alert |
| `scripts/run_experiment.py` | Sec. 6 | Baselines, ablations (Table 7), epsilon sweep |

## Design decisions that go beyond the paper (read before extending)

1. **What is an "update"?** The paper adds Gaussian noise to ∆θ, but gradient-boosted trees have no

   parameter vector that can be averaged. Here each client sends its alpha-weighted class probabilities
    on a shared, **unlabeled reference set** held by the server; the cloud aggregates them, takes the
    argmax as pseudo-labels and grows a global XGBoost+LightGBM on the reference set (federated
    distillation). This is the biggest assumption in the code. Alternatives worth trying: histogram-based
    federated boosting (SecureBoost-style), or tree-by-tree federated bagging.
2. **Eq. 5 has no state.** As written, alpha is recomputed from the current round's metrics, so there is

   nothing to "converge" (the paper's multiplicative-weights/δ<1e-3 description). `alpha_momentum>0`
    adds an EMA across rounds as one way to make it iterative.
3. **Eq. 3 "confidence" is accuracy**; precision is macro-averaged for 6 classes.
4. **Resource terms are proxies.** Clients are simulated in one process; `U_cpu` = cpu-s / wall-s / cores

   and `U_power` = the model's share of cpu-seconds. The paper's power numbers come from a Raspberry Pi 4
    plus a Keysight B2901A SMU, which is not reproduced here.
5. **"5 local epochs"** has no boosting equivalent; `trees_per_round` is used instead.
6. **Secure aggregation is a pairwise-mask simulation** (masks cancel in the sum). No key agreement or

   dropout recovery: do not treat it as a security result.

## Known gaps / open problems

- **DP accounting is incomplete.** Noise is calibrated per reference-set row (rows clipped to L2 ≤ `clip_norm`,
analytic Gaussian σ for the given ε, δ). That is a per-query guarantee: it does not compose to a global ε
over N_ref rows and T rounds. A rigorous version needs RDP/moments accounting (PATE-style) or Frobenius
clipping, which costs far more noise. The ε=1.1 "budget" in the paper is therefore not reproduced
by a clearly defined mechanism here.
- **Utility under DP.** On synthetic data (12 rounds, 10 clients, depth 6): no DP 0.905 accuracy (client
ensemble 0.917); ε=1.1 (σ≈3.4) 0.827; ε=8 (σ≈0.6) 0.903. The noise on the mean of 10 clients is about as large
as the signal, so the paper's "<1.5% loss at ε=1.1" is not obtained from this construction. Synthetic data,
indicative only; re-measure on CICIoV2024. More clients, larger reference sets with vote thresholding, or
data-dependent accounting are natural directions.
- Explanation DP (`federated_shap_importance(dp=True)`) is off by default for the same SNR reason (d=9, K=10).
- Clients do not receive the global model back (no feedback loop); add FedMD-style distillation on the
client side if you want clients to benefit from the consensus.
- Class imbalance is untreated (no resampling/class weights), though the paper's minority classes
(Steering, Gas) are where results will move.
- LIME uses the global ensemble's `predict_proba` with reference-set background stats; the paper's
per-edge-node LIME would use client-local data.
- Communication: `bytes_per_client` is the float32 size of one probability matrix; the paper's 17% saving
and 1.8 MB payload are not modelled.

## Suggested first steps for the new group

1. Run on real CICIoV2024 and compare `summary.csv` against the paper's Tables 6-7.
2. Decide the update/aggregation mechanism (item 1) and the DP accounting; everything privacy-related depends on it.
3. Port the resource profiling to the Pi 4 + SMU setup for the power/CPU claims.

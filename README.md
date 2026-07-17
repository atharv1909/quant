# QUANTIS 2.0 — Rebuilt Backend

This is a from-scratch rebuild of the QUANTIS backend implementing the
**QUANTIS 2.0 Experimentation Playbook**. It replaces the old ad-hoc repo
(`backend/`, `backend_local/backend/` in the original reference files) with
one consistent `quantis` package.

## What changed vs. the old repo, and why

| Playbook section | What it asks for | Where it lives now |
|---|---|---|
| 2.1 Cross-sectional GNN expert | 5th expert, GAT over sector + rolling-correlation graph | `quantis/pipeline/graph_builder.py` (graph construction) + `GNNAlphaExpert` in `quantis/pipeline/alpha_models.py` |
| 2.2 Conformal regime-coupled gate | Replace fixed IC thresholds with calibrated coverage intervals per regime | `quantis/pipeline/conformal_gate.py` |
| 2.4 Load-balanced / sparse gating | Diagnose + fix MoE routing collapse | `quantis/pipeline/gating.py` (`MoEGate`, `gate_collapse_diagnostics`, `load_balancing_loss`) |
| 2.5 RL-controlled gate (comparison arm) | Alternative gate trained on reward, not proxy loss | `RLGateController` in `quantis/pipeline/gating.py` |
| 2.6 T-KAN | Temporal-aware KAN replacing vanilla KAN | `TKANAlphaModel` in `quantis/pipeline/alpha_models.py` |
| 4.1–4.3 Evaluation metrics | IC, Rank-IC, IC-IR, Sharpe/Sortino/Calmar/MDD, Deflated Sharpe, PBO, Diebold-Mariano, BH-FDR | `quantis/evaluation/metrics.py` |
| Phase 0 harness | Fixed walk-forward harness before any new architecture | `quantis/evaluation/walk_forward.py` (`run_walk_forward`) |
| 4.5 Ablations & generalisation | Full model vs. component-removed variants; Nifty50 → Next50 check | `ablation_suite`, `cross_sectional_generalization_check` in `quantis/evaluation/walk_forward.py` |

Every new torch-based component (T-KAN, GNN) automatically falls back to a
torch-free sklearn equivalent if `torch` isn't installed, preserving the
original codebase's "torch-optional" robustness philosophy.

## Package layout

```
quantis/
  config.py                  # all constants incl. new GNN/gate/conformal settings
  api/
    schemas.py                # Pydantic contracts (extended: gnn_alpha, gate_weights,
                               #   gate_diagnostics, conformal_gate)
    router.py                 # REST endpoints, incl. new /api/eval/* routes
  pipeline/
    market_data.py             # yfinance + pandas_ta features, rolling correlation matrix
    graph_builder.py            # Sec 2.1: sector + correlation stock graph
    alpha_models.py             # T-KAN, LightGBM, PatchTST, IL, GNN experts + ensemble builder
    gating.py                   # Sec 2.4/2.5: MoE gate, collapse diagnostics, RL comparison arm
    conformal_gate.py           # Sec 2.2: conformal, regime-coupled efficacy gate
    regime.py                   # HMM regime detector (unchanged core logic)
    portfolio.py                 # Mean-CVaR optimizer, risk metrics, backtest (unchanged core logic)
    nl_parser.py                 # NL goal -> InvestmentGoal (regex/keyword based)
    main_pipeline.py             # orchestrates the full run, wires gate + conformal gate in
  evaluation/
    metrics.py                   # Sec 4.1-4.3 statistics
    walk_forward.py               # Phase 0 harness + ablation suite + generalisation check
  main.py                        # FastAPI app + websockets
requirements.txt
```

## New API endpoints

- `GET /api/eval/gate-diagnostics` — Sec 2.4 collapse check (run this first).
- `GET /api/eval/ablation` — Sec 4.5 ablation table (full model / no-GNN / equal-weight / single-best / static-prior).
- `GET /api/eval/generalization` — Sec 4.5 Nifty 50 → Nifty Next 50 check.
- `GET /api/eval/walk-forward?expert=lgbm|tkan|il` — Phase 0 walk-forward harness for one expert.

`POST /api/analyze` now also returns `gate_diagnostics` and `conformal_gate`
fields in the `PortfolioResult` payload, alongside the existing `signals`,
`weights`, `risk`, and `backtest` fields (each `AlphaSignal` now also carries
`gnn_alpha` and per-stock `gate_weights`).

## Running it

```bash
pip install -r requirements.txt --break-system-packages   # torch optional but recommended
uvicorn quantis.main:app --reload --port 8000
```

## Suggested next steps (per the playbook's own execution plan)

1. Hit `/api/eval/gate-diagnostics` first — confirm the MoE gate isn't collapsed.
2. Run `/api/eval/walk-forward?expert=lgbm` (and `tkan`, `il`) to populate the
   Phase-0 baseline table before trusting any GNN/conformal-gate result.
3. Use `evaluation.metrics.deflated_sharpe_ratio` / `probability_of_backtest_overfitting`
   / `diebold_mariano_test` on the walk-forward output before reporting any
   headline Sharpe number.
4. Only then lean on `/api/eval/ablation` to argue the GNN expert's contribution.

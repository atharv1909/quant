"""Walk-Forward Evaluation Harness — Experimentation Playbook Sec 4.5 / Phase 0.

`run_walk_forward` is the ONE harness every other evaluation entry point in
this module (ablation, generalisation, gate diagnostics) reuses, so a fold
boundary or embargo bug only has to be fixed in one place.

Design choices that make this error-proof for unattended/CI use:
  - A fold that fails (insufficient data, a model exception, a NaN blowup)
    is recorded with `"failed": True` and a reason, and the harness moves on
    to the next fold rather than aborting the whole run.
  - Every aggregate stat is computed only over folds that succeeded; the
    manifest reports `n_folds_total` vs `n_folds_used` so a reader can see
    if silent data loss happened.
  - No component is trusted to have `.fit`/`.predict` behave — every call
    into pipeline code is wrapped.
"""
from __future__ import annotations
import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from quantis.config import WF_TRAIN_DAYS, WF_TEST_DAYS, WF_STEP_DAYS, WF_EMBARGO_DAYS, PBO_N_PARTITIONS
from quantis.evaluation import metrics as M

logger = logging.getLogger("quantis.evaluation.walk_forward")


# ─────────────────────────── fold construction ─────────────────────────────

def _build_folds(n_rows: int, train: int = WF_TRAIN_DAYS, test: int = WF_TEST_DAYS,
                  step: int = WF_STEP_DAYS, embargo: int = WF_EMBARGO_DAYS) -> list[tuple[slice, slice]]:
    """Non-overlapping-test, embargoed walk-forward fold indices. Returns []
    (never raises) if there isn't enough data for even one fold.
    """
    folds = []
    if n_rows < train + embargo + test:
        return folds
    start = 0
    while start + train + embargo + test <= n_rows:
        train_slice = slice(start, start + train)
        test_slice = slice(start + train + embargo, start + train + embargo + test)
        folds.append((train_slice, test_slice))
        start += step
    return folds


def _panel_from_stock_data(stock_data: dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Aligns all tickers on a common date index (inner join) so fold slicing
    by row index is meaningful across the whole universe. Returns None if
    there isn't a usable common index.
    """
    valid = {t: df for t, df in (stock_data or {}).items() if df is not None and len(df) > 0}
    if len(valid) < 2:
        return None
    common_idx = None
    for df in valid.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    if common_idx is None or len(common_idx) < WF_TRAIN_DAYS + WF_EMBARGO_DAYS + WF_TEST_DAYS:
        return None
    return pd.DataFrame(index=common_idx.sort_values())


# ─────────────────────────── core harness ──────────────────────────────────

def run_walk_forward(
    stock_data: dict[str, pd.DataFrame], nifty_returns: pd.Series,
    model_factory: Callable[[], object], label_horizon: int = 5,
) -> dict:
    """Runs `model_factory()` (must expose `.fit(X, y)` / `.predict(X)`)
    across embargoed walk-forward folds built from the *shortest* ticker's
    history. Returns a JSON-serialisable manifest — never raises.
    """
    from quantis.pipeline.market_data import FEATURE_COLS

    try:
        valid = {t: df for t, df in (stock_data or {}).items()
                 if df is not None and len(df) >= WF_TRAIN_DAYS + WF_EMBARGO_DAYS + WF_TEST_DAYS + label_horizon}
        if not valid:
            return {"status": "insufficient_data", "n_folds_total": 0, "n_folds_used": 0, "folds": []}

        # Use the ticker with the most history to define fold boundaries;
        # per-ticker slicing below re-aligns by date, not by raw row offset,
        # so uneven-length tickers don't misalign.
        ref_ticker = max(valid, key=lambda t: len(valid[t]))
        ref_dates = valid[ref_ticker].index
        folds = _build_folds(len(ref_dates))
        if not folds:
            return {"status": "insufficient_data", "n_folds_total": 0, "n_folds_used": 0, "folds": []}

        fold_reports = []
        for i, (train_sl, test_sl) in enumerate(folds):
            report = _run_single_fold(valid, ref_dates, train_sl, test_sl, model_factory,
                                       label_horizon, nifty_returns, FEATURE_COLS)
            report["fold_index"] = i
            fold_reports.append(report)

        used = [f for f in fold_reports if not f.get("failed")]
        sharpe_list = [f["sharpe"] for f in used]
        ic_list = [f["ic"] for f in used if f.get("ic") is not None]

        return {
            "status": "ok" if used else "all_folds_failed",
            "n_folds_total": len(fold_reports),
            "n_folds_used": len(used),
            "folds": fold_reports,
            "summary": {
                "mean_sharpe": float(np.mean(sharpe_list)) if sharpe_list else None,
                "mean_ic": float(np.mean(ic_list)) if ic_list else None,
                "ic_ir": M.ic_ir(ic_list) if ic_list else None,
            },
        }
    except Exception as e:
        logger.exception("run_walk_forward crashed at the outer level")
        return {"status": "error", "error": str(e), "n_folds_total": 0, "n_folds_used": 0, "folds": []}


def _run_single_fold(valid, ref_dates, train_sl, test_sl, model_factory, label_horizon,
                      nifty_returns, feature_cols) -> dict:
    try:
        train_dates = ref_dates[train_sl]
        test_dates = ref_dates[test_sl]
        if len(train_dates) == 0 or len(test_dates) == 0:
            return {"failed": True, "reason": "empty date slice"}

        X_train, y_train = _build_xy(valid, train_dates, feature_cols, nifty_returns, label_horizon)
        X_test, y_test = _build_xy(valid, test_dates, feature_cols, nifty_returns, label_horizon)
        if len(X_train) < 20 or len(X_test) < 5:
            return {"failed": True, "reason": f"too few samples (train={len(X_train)}, test={len(X_test)})"}

        model = model_factory()
        model.fit(X_train, y_train)
        preds = np.asarray(model.predict(X_test), dtype=np.float64)

        strategy_returns = np.sign(preds) * y_test  # simple long/short proxy for a walk-forward Sharpe
        ic = M.information_coefficient(preds, y_test)

        return {
            "failed": False,
            "train_start": str(train_dates[0].date()) if hasattr(train_dates[0], "date") else str(train_dates[0]),
            "test_start": str(test_dates[0].date()) if hasattr(test_dates[0], "date") else str(test_dates[0]),
            "test_end": str(test_dates[-1].date()) if hasattr(test_dates[-1], "date") else str(test_dates[-1]),
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "ic": ic, "rank_ic": M.rank_ic(preds, y_test),
            "sharpe": M.sharpe_ratio(strategy_returns), "hit_rate": M.hit_rate(strategy_returns, np.zeros_like(strategy_returns)),
        }
    except Exception as e:
        logger.warning("Fold failed with exception: %s", e)
        return {"failed": True, "reason": f"exception: {e}"}


def _build_xy(valid: dict[str, pd.DataFrame], dates, feature_cols, nifty_returns, label_horizon):
    X_rows, y_rows = [], []
    for t, df in valid.items():
        sub = df.loc[df.index.isin(dates)]
        if len(sub) < 2:
            continue
        missing = [c for c in feature_cols if c not in sub.columns]
        if missing:
            continue
        feat = sub[feature_cols].values.astype(np.float64)
        close = sub["close"].values if "close" in sub.columns else None
        if close is None:
            continue
        for i in range(len(sub) - label_horizon):
            row = feat[i]
            if not np.isfinite(row).all():
                continue
            fwd = (close[i + label_horizon] - close[i]) / (close[i] + M.EPS)
            date = sub.index[i]
            nifty_fwd = 0.0
            if nifty_returns is not None and len(nifty_returns) and date in nifty_returns.index:
                loc = nifty_returns.index.get_loc(date)
                end = min(loc + label_horizon, len(nifty_returns))
                nifty_fwd = float(nifty_returns.iloc[loc:end].sum())
            alpha = fwd - nifty_fwd
            if np.isfinite(alpha):
                X_rows.append(row)
                y_rows.append(alpha)
    if not X_rows:
        return np.empty((0, len(feature_cols))), np.empty(0)
    return np.array(X_rows), np.array(y_rows)


# ─────────────────────────── gate collapse diagnostic ──────────────────────

def gate_collapse_check(stock_data: dict[str, pd.DataFrame], nifty_returns: pd.Series, regime_state: str) -> dict:
    """Sec 2.4 — cheap, fast: is the MoE gate secretly a 1-2 expert model?"""
    try:
        from quantis.pipeline.alpha_models import build_alpha_signals
        from quantis.pipeline.market_data import prepare_feature_matrix

        X, _ = prepare_feature_matrix(stock_data)
        if X.empty:
            return {"status": "insufficient_data"}
        signals, gate_diag = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
        weight_matrix = np.array([s.get("gate_weights", []) for s in signals if s.get("gate_weights")])
        if weight_matrix.size == 0:
            return {"status": "no_gate_weights_returned", "gate_diagnostics": gate_diag}
        return {"status": "ok", "gate_diagnostics": gate_diag,
                "per_stock_weight_std": [round(float(s), 4) for s in weight_matrix.std(axis=0)],
                "n_stocks": int(weight_matrix.shape[0])}
    except Exception as e:
        logger.exception("gate_collapse_check failed")
        return {"status": "error", "error": str(e)}


# ─────────────────────────── ablation suite ─────────────────────────────────

def ablation_suite(stock_data: dict[str, pd.DataFrame], nifty_returns: pd.Series, regime_state: str) -> dict:
    """Sec 4.5 ablation table: full model vs. component-removed variants.
    Each arm is computed independently and wrapped so one arm's failure
    doesn't blank out the rest of the table.
    """
    from quantis.pipeline.market_data import prepare_feature_matrix

    X, _ = prepare_feature_matrix(stock_data)
    if X.empty:
        return {"status": "insufficient_data", "arms": {}}

    arms: dict[str, dict] = {}

    def _safe_arm(name: str, fn: Callable[[], dict]):
        try:
            arms[name] = fn()
        except Exception as e:
            logger.warning("Ablation arm '%s' failed: %s", name, e)
            arms[name] = {"status": "error", "error": str(e)}

    _safe_arm("full_model", lambda: _score_signals(*_full_signals(X, stock_data, regime_state, nifty_returns)))
    _safe_arm("no_gnn", lambda: _score_signals(*_ablate_expert(X, stock_data, regime_state, nifty_returns, drop="gnn_alpha")))
    _safe_arm("equal_weight_ensemble", lambda: _score_signals(*_equal_weight_signals(X, stock_data, regime_state, nifty_returns)))
    _safe_arm("single_best_expert", lambda: _score_signals(*_single_best_expert_signals(X, stock_data, regime_state, nifty_returns)))
    _safe_arm("static_gate_prior", lambda: _score_signals(*_static_prior_signals(X, stock_data, regime_state, nifty_returns)))
    _safe_arm("nifty_buy_and_hold", lambda: _benchmark_score(nifty_returns))

    return {"status": "ok", "arms": arms}


def _full_signals(X, stock_data, regime_state, nifty_returns):
    from quantis.pipeline.alpha_models import build_alpha_signals
    signals, _ = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
    final = np.array([s["final_alpha"] for s in signals])
    tickers = [s["ticker"] for s in signals]
    return tickers, final


def _ablate_expert(X, stock_data, regime_state, nifty_returns, drop: str):
    """Re-derive final_alpha with one expert's contribution zeroed and the
    remaining gate weights renormalised — isolates that expert's marginal
    contribution without retraining the gate.
    """
    from quantis.pipeline.alpha_models import build_alpha_signals
    signals, _ = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
    key_order = ["kan_alpha", "lgbm_alpha", "patchtst_alpha", "il_alpha", "gnn_alpha"]
    drop_idx = key_order.index(drop) if drop in key_order else -1
    tickers, adjusted = [], []
    for s in signals:
        w = np.array(s.get("gate_weights") or [0.2] * 5, dtype=np.float64)
        vals = np.array([s.get(k, 0.0) for k in key_order], dtype=np.float64)
        if drop_idx >= 0:
            w[drop_idx] = 0.0
            if w.sum() > M.EPS:
                w = w / w.sum()
        tickers.append(s["ticker"])
        adjusted.append(float(np.dot(w, vals)))
    return tickers, np.array(adjusted)


def _equal_weight_signals(X, stock_data, regime_state, nifty_returns):
    from quantis.pipeline.alpha_models import build_alpha_signals
    signals, _ = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
    key_order = ["kan_alpha", "lgbm_alpha", "patchtst_alpha", "il_alpha", "gnn_alpha"]
    tickers, vals = [], []
    for s in signals:
        arr = np.array([s.get(k, 0.0) for k in key_order], dtype=np.float64)
        tickers.append(s["ticker"])
        vals.append(float(np.mean(arr)))
    return tickers, np.array(vals)


def _single_best_expert_signals(X, stock_data, regime_state, nifty_returns):
    from quantis.pipeline.alpha_models import build_alpha_signals
    signals, _ = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
    key_order = ["kan_alpha", "lgbm_alpha", "patchtst_alpha", "il_alpha", "gnn_alpha"]
    stacked = np.array([[s.get(k, 0.0) for k in key_order] for s in signals], dtype=np.float64)
    if stacked.size == 0:
        return [], np.array([])
    best_idx = int(np.argmax(np.abs(stacked).mean(axis=0)))
    tickers = [s["ticker"] for s in signals]
    return tickers, stacked[:, best_idx]


def _static_prior_signals(X, stock_data, regime_state, nifty_returns):
    from quantis.pipeline.alpha_models import build_alpha_signals
    from quantis.pipeline.gating import MoEGate
    signals, _ = build_alpha_signals(X, stock_data, regime_state, nifty_returns)
    key_order = ["kan_alpha", "lgbm_alpha", "patchtst_alpha", "il_alpha", "gnn_alpha"]
    prior = MoEGate.static_prior(regime_state)
    tickers, vals = [], []
    for s in signals:
        arr = np.array([s.get(k, 0.0) for k in key_order], dtype=np.float64)
        tickers.append(s["ticker"])
        vals.append(float(np.dot(prior, arr)))
    return tickers, np.array(vals)


def _score_signals(tickers: list[str], alphas: np.ndarray) -> dict:
    if len(tickers) == 0 or alphas.size == 0:
        return {"status": "no_signals"}
    strategy_proxy = np.sign(alphas) * np.abs(alphas)  # direction-weighted proxy return
    return {
        "status": "ok", "n_stocks": len(tickers),
        "mean_alpha": round(float(np.mean(alphas)), 6),
        "alpha_dispersion": round(float(np.std(alphas)), 6),
        "sharpe_proxy": round(M.sharpe_ratio(strategy_proxy), 4),
    }


def _benchmark_score(nifty_returns: pd.Series) -> dict:
    if nifty_returns is None or len(nifty_returns) < 20:
        return {"status": "insufficient_data"}
    r = nifty_returns.dropna().values
    return {"status": "ok", "sharpe": round(M.sharpe_ratio(r), 4),
            "annual_return": round(float(np.mean(r)) * 252, 4), "max_drawdown": round(M.max_drawdown(r), 4)}


# ─────────────────────────── cross-sectional generalisation ────────────────

def cross_sectional_generalization_check(
    universe_a: dict[str, pd.DataFrame], universe_b: dict[str, pd.DataFrame],
    nifty_returns: pd.Series, regime_state: str,
) -> dict:
    """Sec 4.5 — does performance hold if you swap Nifty 50 for Nifty Next 50
    WITHOUT retuning. Trains once on universe_a, scores signal quality on
    both universes' held-out feature matrices (models aren't retrained on B).
    """
    try:
        from quantis.pipeline.market_data import prepare_feature_matrix
        from quantis.pipeline.alpha_models import build_alpha_signals

        Xa, _ = prepare_feature_matrix(universe_a)
        Xb, _ = prepare_feature_matrix(universe_b)
        if Xa.empty or Xb.empty:
            return {"status": "insufficient_data"}

        sig_a, _ = build_alpha_signals(Xa, universe_a, regime_state, nifty_returns)
        sig_b, _ = build_alpha_signals(Xb, universe_b, regime_state, nifty_returns)

        score_a = _score_signals([s["ticker"] for s in sig_a], np.array([s["final_alpha"] for s in sig_a]))
        score_b = _score_signals([s["ticker"] for s in sig_b], np.array([s["final_alpha"] for s in sig_b]))

        degradation = None
        if score_a.get("status") == "ok" and score_b.get("status") == "ok" and score_a["sharpe_proxy"] not in (0, None):
            degradation = round(1 - (score_b["sharpe_proxy"] / (score_a["sharpe_proxy"] + M.EPS)), 4)

        return {"status": "ok", "universe_a_nifty50": score_a, "universe_b_next50": score_b,
                "sharpe_degradation_pct": degradation}
    except Exception as e:
        logger.exception("cross_sectional_generalization_check failed")
        return {"status": "error", "error": str(e)}

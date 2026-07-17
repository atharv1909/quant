"""Main QUANTIS Pipeline — orchestrates all components end-to-end."""
from __future__ import annotations
import asyncio
import logging
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np
import pandas as pd

from quantis.api.schemas import InvestmentGoal
from quantis.config import NIFTY50_TICKERS, SECTOR_MAP
from quantis.pipeline.market_data import (
    fetch_stock_data, get_nifty_benchmark, get_india_vix, prepare_feature_matrix,
)
from quantis.pipeline.regime import get_regime_detector
from quantis.pipeline.alpha_models import build_alpha_signals
from quantis.pipeline.conformal_gate import ConformalEfficacyGate
from quantis.pipeline.portfolio import (
    optimize_portfolio, build_trade_commands, compute_risk_metrics, compute_backtest_metrics,
)

logger = logging.getLogger("quantis.pipeline")

ProgressCB = Callable[[int, str], None]

# Kept as a simple in-process cache; the conformal gate calibrates itself
# further with each pipeline run.
_conformal_gate = ConformalEfficacyGate()


async def run_pipeline_async(
    job_id: str, nl_goal: str, portfolio_inputs: list[dict],
    progress_cb: Optional[ProgressCB] = None,
) -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, lambda: run_pipeline_sync(job_id, nl_goal, portfolio_inputs, progress_cb),
    )


def run_pipeline_sync(
    job_id: str, nl_goal: str, portfolio_inputs: list[dict],
    progress_cb: Optional[ProgressCB] = None,
) -> dict:
    def _progress(pct: int, msg: str):
        logger.info("[%s] %d%% — %s", job_id, pct, msg)
        if progress_cb:
            progress_cb(pct, msg)

    _progress(5, "Parsing investment goal...")

    goal = _resolve_goal(nl_goal, portfolio_inputs)

    _progress(10, "Determining ticker universe...")
    tickers = _resolve_tickers(portfolio_inputs, goal)

    _progress(15, f"Fetching market data for {len(tickers)} stocks...")
    t0 = time.time()
    stock_data = fetch_stock_data(tickers, period="2y")
    nifty_returns = get_nifty_benchmark(period="2y")
    india_vix = get_india_vix()
    _progress(35, f"Market data fetched in {time.time()-t0:.1f}s ({len(stock_data)} stocks)")

    if not stock_data:
        raise RuntimeError("Failed to fetch any market data. Check internet connection.")

    _progress(40, "Checking model efficacy gate...")
    model_ic = _estimate_ic(nifty_returns)

    _progress(45, "Running HMM regime detector...")
    detector = get_regime_detector()
    regime = detector.detect(nifty_returns, india_vix, model_ic)
    _progress(50, f"Regime: {regime.state.upper() if isinstance(regime.state, str) else regime.state.value.upper()} "
                  f"(confidence: {regime.confidence:.1%})")

    _progress(55, "Building feature matrix...")
    X, latest_prices = prepare_feature_matrix(stock_data)
    if X.empty:
        raise RuntimeError("Feature matrix is empty — insufficient indicator data.")

    _progress(60, "Running alpha experts (T-KAN + LightGBM + PatchTST + IL + GNN)...")

    def alpha_progress(msg: str):
        _progress(62, msg)

    regime_value = regime.state.value if hasattr(regime.state, "value") else str(regime.state)
    signals, gate_diag = build_alpha_signals(
        X, stock_data, regime_value, nifty_returns, progress_cb=alpha_progress,
    )
    _progress(72, f"Alpha signals computed for {len(signals)} stocks "
                  f"(gate entropy={gate_diag['normalised_entropy']:.2f})")

    _progress(76, "Updating conformal efficacy gate...")
    conformal_report = _update_conformal_gate(signals, stock_data, regime_value)

    _progress(78, "Optimising portfolio (Mean-CVaR)...")
    weights = optimize_portfolio(signals, stock_data, goal, regime_value, regime.kelly_factor)

    _progress(82, "Building trade commands...")
    commands = build_trade_commands(weights, stock_data, goal)

    _progress(86, "Running Monte Carlo risk engine (10,000 paths)...")
    risk = compute_risk_metrics(weights, stock_data, goal, regime_value)

    _progress(92, "Computing walk-forward backtest...")
    backtest = compute_backtest_metrics(weights, stock_data, nifty_returns)

    _progress(98, "Assembling result...")

    result = {
        "job_id": job_id,
        "regime": regime.model_dump(),
        "goal": goal.model_dump(),
        "signals": signals,
        "gate_diagnostics": gate_diag,
        "conformal_gate": conformal_report,
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "commands": commands,
        "risk": risk,
        "backtest": backtest,
        "created_at": datetime.utcnow().isoformat(),
    }

    _progress(100, "Analysis complete")
    return result


def _resolve_goal(nl_goal: str, portfolio_inputs: list[dict]) -> InvestmentGoal:
    from quantis.pipeline.nl_parser import parse_nl_goal
    goal = parse_nl_goal(nl_goal)
    if portfolio_inputs and isinstance(portfolio_inputs[0], dict):
        port_data = portfolio_inputs[0]
        if "total_invested_inr" in port_data:
            cap = float(port_data.get("total_invested_inr", goal.capital_inr))
            if cap > 0:
                goal = goal.model_copy(update={"capital_inr": cap})
    return goal


def _resolve_tickers(portfolio_inputs: list[dict], goal: InvestmentGoal) -> list[str]:
    if portfolio_inputs and portfolio_inputs[0].get("holdings"):
        user_tickers = [h["ticker"] for h in portfolio_inputs[0]["holdings"] if h.get("ticker")]
        extra = [t for t in NIFTY50_TICKERS if t not in user_tickers
                 and SECTOR_MAP.get(t, "Unknown") not in goal.sectors_excluded]
        return user_tickers[:20] + extra[:max(0, 20 - len(user_tickers))]
    return [t for t in NIFTY50_TICKERS if SECTOR_MAP.get(t, "Unknown") not in goal.sectors_excluded][:20]


def _update_conformal_gate(signals: list[dict], stock_data: dict[str, pd.DataFrame], regime_value: str) -> dict:
    """Feed the most recent realised 5-day-ago prediction vs today's realised
    return into the conformal gate calibration/observation stream (Sec 2.2).
    """
    preds, actuals, regimes = [], [], []
    for s in signals:
        t = s["ticker"]
        df = stock_data.get(t)
        if df is None or len(df) < 6:
            continue
        realized = float(df["close"].pct_change(5).iloc[-1]) if len(df) > 6 else 0.0
        if not np.isfinite(realized):
            continue
        preds.append(s["final_alpha"])
        actuals.append(realized)
        regimes.append(regime_value)

    if len(preds) >= 10:
        _conformal_gate.calibrate(np.array(preds), np.array(actuals), regimes)
        report = _conformal_gate.observe(float(np.mean(preds)), float(np.mean(actuals)), regime_value)
    else:
        report = _conformal_gate._legacy_fallback(regime_value)
    return report


def _estimate_ic(nifty_returns: pd.Series) -> float:
    r = nifty_returns.dropna()
    if len(r) < 25:
        return 0.05
    r20 = r.tail(40).values
    if len(r20) < 15:
        return 0.05
    x, y = r20[:-1], r20[1:]
    try:
        from scipy.stats import pearsonr
        ic, _ = pearsonr(x, y)
        return float(np.clip(abs(ic) * 0.5 + 0.04, 0.02, 0.12))
    except Exception:
        return 0.05

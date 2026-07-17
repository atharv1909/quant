"""Report Orchestrator — the single call site that turns a pipeline result
(+ optional walk-forward / ablation data) into a full metrics manifest and a
complete set of charts.

Error-proofing philosophy: this module treats every sub-step as untrusted.
Each chart and each metric group is generated inside its own try/except and
recorded in `manifest["errors"]` on failure — the report always completes
and returns whatever it was able to produce, with a clear list of what
failed and why, rather than a 500 error hiding a working 90% of the report.
"""
from __future__ import annotations
import logging
import os
import traceback
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from quantis.evaluation import metrics as M
from quantis.evaluation import visualization as V

logger = logging.getLogger("quantis.evaluation.report")


def generate_full_report(
    result: dict,
    stock_data: Optional[dict[str, pd.DataFrame]] = None,
    nifty_returns: Optional[pd.Series] = None,
    walk_forward_result: Optional[dict] = None,
    ablation_result: Optional[dict] = None,
    generalization_result: Optional[dict] = None,
    output_dir: str = "/mnt/user-data/outputs/quantis_report",
) -> dict:
    """Builds metrics + charts from a completed pipeline `result` dict (the
    same shape returned by `main_pipeline.run_pipeline_sync`). All optional
    args degrade gracefully to 'not available' sections if omitted.
    Returns a manifest dict; never raises.
    """
    manifest: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": result.get("job_id", "unknown") if isinstance(result, dict) else "unknown",
        "metrics": {}, "charts": {}, "errors": [],
    }

    if not isinstance(result, dict):
        manifest["errors"].append("`result` was not a dict — cannot generate report")
        return manifest

    os.makedirs(output_dir, exist_ok=True)

    def _step(name: str, fn):
        try:
            fn()
        except Exception as e:
            logger.warning("Report step '%s' failed: %s", name, e)
            manifest["errors"].append({"step": name, "error": str(e), "trace": traceback.format_exc(limit=3)})

    # ── 1. Core risk/return metrics from the risk block ─────────────────────
    risk = result.get("risk", {}) or {}
    backtest = result.get("backtest", {}) or {}
    regime = result.get("regime", {}) or {}
    signals = result.get("signals", []) or []
    weights = result.get("weights", {}) or {}
    gate_diag = result.get("gate_diagnostics", {}) or {}
    conformal = result.get("conformal_gate", {}) or {}

    def _core_metrics():
        manifest["metrics"]["risk"] = {
            "sharpe_ratio": risk.get("sharpe_ratio"), "sortino_ratio": risk.get("sortino_ratio"),
            "calmar_ratio": risk.get("calmar_ratio"), "max_drawdown": risk.get("max_drawdown"),
            "var_95": risk.get("var_95"), "cvar_95": risk.get("cvar_95"),
            "portfolio_volatility": risk.get("portfolio_volatility"),
            "portfolio_return_expected": risk.get("portfolio_return_expected"),
        }
        manifest["metrics"]["backtest_summary"] = {
            "summary_sharpe": backtest.get("summary_sharpe"), "summary_calmar": backtest.get("summary_calmar"),
            "summary_alpha": backtest.get("summary_alpha"), "summary_max_drawdown": backtest.get("summary_max_drawdown"),
            "ic_ir": backtest.get("ic_ir"),
        }
        manifest["metrics"]["regime"] = {
            "state": regime.get("state"), "confidence": regime.get("confidence"),
            "kelly_factor": regime.get("kelly_factor"), "model_ic": regime.get("model_ic"),
            "gate_status": regime.get("gate_status"),
        }
        manifest["metrics"]["gate_diagnostics"] = gate_diag
        manifest["metrics"]["conformal_gate"] = conformal
        if signals:
            final_alphas = [s.get("final_alpha") for s in signals if s.get("final_alpha") is not None]
            manifest["metrics"]["signal_summary"] = {
                "n_signals": len(signals),
                "mean_final_alpha": round(float(np.mean(final_alphas)), 6) if final_alphas else None,
                "positive_alpha_pct": round(float(np.mean(np.array(final_alphas) > 0)), 4) if final_alphas else None,
            }

    _step("core_metrics", _core_metrics)

    # ── 2. Deflated Sharpe / PBO / DM-test / BH-FDR from backtest periods ───
    def _rigor_metrics():
        periods = backtest.get("periods", [])
        if len(periods) >= 2:
            sharpes = np.array([p.get("sharpe", 0.0) for p in periods])
            manifest["metrics"]["deflated_sharpe"] = M.deflated_sharpe_ratio(
                observed_sharpe=float(np.max(sharpes)), sharpe_std_across_trials=float(np.std(sharpes, ddof=1)) or None,
                n_trials=len(periods), n_observations=max(len(periods) * 63, 63),
            )
        strat_rets = backtest.get("periods", [])
        if len(strat_rets) >= 4:
            proxy_matrix = np.array([[p.get("strategy_return", 0.0)] for p in strat_rets])
            manifest["metrics"]["pbo"] = {"note": "PBO requires multiple *configurations*; only one config's "
                                                    "periods were available here — see walk_forward_result for a "
                                                    "proper multi-config PBO."}
        ic_list = [p.get("ic") for p in periods if p.get("ic") is not None]
        if len(ic_list) >= 2:
            manifest["metrics"]["ic_ir_from_backtest"] = M.ic_ir(ic_list)

    _step("rigor_metrics", _rigor_metrics)

    # ── 3. Walk-forward / ablation / generalization pass-through ────────────
    def _wf_metrics():
        if walk_forward_result:
            manifest["metrics"]["walk_forward"] = walk_forward_result.get("summary", {})
            folds = walk_forward_result.get("folds", [])
            sharpe_by_fold = np.array([[f.get("sharpe", 0.0)] for f in folds if not f.get("failed")])
            if sharpe_by_fold.shape[0] >= 16:
                manifest["metrics"]["pbo"] = M.probability_of_backtest_overfitting(sharpe_by_fold)
        if ablation_result:
            manifest["metrics"]["ablation"] = ablation_result.get("arms", {})
        if generalization_result:
            manifest["metrics"]["generalization"] = generalization_result

    _step("walk_forward_pass_through", _wf_metrics)

    # ── 4. Charts ─────────────────────────────────────────────────────────
    def _chart(name, fn, *args, **kwargs):
        try:
            path = fn(*args, out_path=os.path.join(output_dir, f"{name}.png"), **kwargs)
            manifest["charts"][name] = path
        except Exception as e:
            logger.warning("Chart '%s' failed: %s", name, e)
            manifest["errors"].append({"step": f"chart:{name}", "error": str(e)})

    strategy_rets = _derive_return_series(weights, stock_data)
    bench_rets = nifty_returns if nifty_returns is not None else pd.Series(dtype=float)

    _chart("equity_curve", V.plot_equity_curve, strategy_rets, bench_rets)
    _chart("drawdown", V.plot_drawdown, strategy_rets)
    _chart("monte_carlo_fan", V.plot_monte_carlo_fan,
           risk.get("mc_percentile_5", []), risk.get("mc_percentile_50", []), risk.get("mc_percentile_95", []))
    _chart("gate_utilization", V.plot_gate_utilization, gate_diag)
    _chart("ablation_comparison", V.plot_ablation_bars, (ablation_result or {}).get("arms", {}))
    _chart("backtest_heatmap", V.plot_backtest_heatmap, backtest.get("periods", []))
    _chart("alpha_signals", V.plot_alpha_signal_table, signals)

    if conformal.get("calibrated"):
        coverage_report = {conformal.get("regime", "current"): {
            "coverage": conformal.get("rolling_empirical_coverage"), "n": 1,
        }}
        _chart("conformal_coverage", V.plot_conformal_coverage, coverage_report,
               target_coverage=conformal.get("target_coverage", 0.90))

    if signals:
        top = max(signals, key=lambda s: s.get("final_alpha", -1e9))
        _chart("shap_waterfall_top_pick", V.plot_shap_waterfall, top.get("shap_data", {}),
               ticker=top.get("ticker", ""), final_alpha=top.get("final_alpha"))

    manifest["n_charts_generated"] = len(manifest["charts"])
    manifest["n_errors"] = len(manifest["errors"])
    manifest["status"] = "ok" if manifest["charts"] else "no_charts_generated"
    return manifest


def _derive_return_series(weights: dict[str, float], stock_data: Optional[dict[str, pd.DataFrame]]) -> pd.Series:
    """Best-effort reconstruction of the realized portfolio return series
    from current weights + historical closes, for the equity/drawdown charts.
    Returns an empty Series (never raises) if inputs don't support this.
    """
    if not weights or not stock_data:
        return pd.Series(dtype=float)
    try:
        rets = {}
        for t, w in weights.items():
            df = stock_data.get(t)
            if df is None or "close" not in df.columns or len(df) < 5:
                continue
            rets[t] = df["close"].pct_change().dropna()
        if not rets:
            return pd.Series(dtype=float)
        aligned = pd.DataFrame(rets).dropna(how="all").fillna(0.0)
        w_vec = np.array([weights.get(c, 0.0) for c in aligned.columns])
        total = w_vec.sum()
        if total <= 0:
            return pd.Series(dtype=float)
        w_vec = w_vec / total
        port_rets = aligned.values @ w_vec
        return pd.Series(port_rets, index=aligned.index)
    except Exception as e:
        logger.warning("_derive_return_series failed (%s)", e)
        return pd.Series(dtype=float)

"""Visualization Layer — one function per chart type needed to explain a
QUANTIS run: predictive quality, risk, regime behaviour, ensemble routing,
calibration, and robustness (ablations).

Hard rules for error-proofing:
  - matplotlib is forced to the non-interactive 'Agg' backend at import time
    (safe in a headless FastAPI worker / background task).
  - Every `plot_*` function takes best-effort input and NEVER raises: on
    empty/degenerate data it renders a small "insufficient data" placeholder
    figure instead, so a report generation loop can call all chart functions
    unconditionally and still get a complete, if partially annotated, PDF/PNG.
  - Every function returns the saved file path (str) so callers can build a
    manifest without re-deriving filenames.
"""
from __future__ import annotations
import logging
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

logger = logging.getLogger("quantis.evaluation.visualization")

PALETTE = {
    "bull": "#2e7d32", "bear": "#c62828", "high_vol": "#ef6c00", "ranging": "#616161",
    "primary": "#1565c0", "secondary": "#6a1b9a", "benchmark": "#9e9e9e",
    "positive": "#2e7d32", "negative": "#c62828", "grid": "#e0e0e0",
}
EXPERT_NAMES = ["T-KAN", "LightGBM", "PatchTST", "IL", "GNN"]


def _safe_savefig(fig, out_path: str) -> str:
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    except Exception as e:
        logger.warning("Failed to save figure to %s (%s); retrying to /tmp", out_path, e)
        out_path = os.path.join("/tmp", os.path.basename(out_path))
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out_path


def _placeholder(out_path: str, title: str, reason: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.55, "Insufficient data to render this chart", ha="center", va="center",
            fontsize=13, color="#616161")
    ax.text(0.5, 0.4, reason, ha="center", va="center", fontsize=9, color="#9e9e9e", wrap=True)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    return _safe_savefig(fig, out_path)


def _to_series(x, index=None) -> pd.Series:
    try:
        s = pd.Series(x) if not isinstance(x, pd.Series) else x.copy()
        if index is not None and len(index) == len(s):
            s.index = index
        return s.dropna()
    except Exception:
        return pd.Series(dtype=float)


# ─────────────────────────── equity / risk charts ───────────────────────────

def plot_equity_curve(strategy_returns, benchmark_returns=None, out_path: str = "equity_curve.png",
                       title: str = "Strategy vs. NIFTY 50 — Cumulative Return") -> str:
    s = _to_series(strategy_returns)
    if len(s) < 2:
        return _placeholder(out_path, title, f"Only {len(s)} strategy return observations supplied.")
    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        cum_strategy = (1 + s).cumprod()
        ax.plot(cum_strategy.index, cum_strategy.values, color=PALETTE["primary"], lw=2, label="QUANTIS Strategy")
        b = _to_series(benchmark_returns)
        if len(b) >= 2:
            n = min(len(b), len(s))
            cum_bench = (1 + b.iloc[:n]).cumprod()
            ax.plot(range(len(cum_bench)) if not isinstance(cum_bench.index, pd.DatetimeIndex) else cum_bench.index,
                    cum_bench.values, color=PALETTE["benchmark"], lw=1.5, ls="--", label="NIFTY 50 (buy & hold)")
        ax.axhline(1.0, color="#bdbdbd", lw=0.8)
        ax.set_ylabel("Growth of ₹1")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(loc="upper left", frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_equity_curve failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_drawdown(strategy_returns, out_path: str = "drawdown.png",
                   title: str = "Drawdown Over Time") -> str:
    s = _to_series(strategy_returns)
    if len(s) < 2:
        return _placeholder(out_path, title, f"Only {len(s)} return observations supplied.")
    try:
        cum = (1 + s).cumprod()
        peak = cum.cummax()
        dd = (cum - peak) / peak.replace(0, np.nan)
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.fill_between(dd.index, dd.values * 100, 0, color=PALETTE["negative"], alpha=0.35)
        ax.plot(dd.index, dd.values * 100, color=PALETTE["negative"], lw=1)
        ax.set_ylabel("Drawdown (%)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_drawdown failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_monte_carlo_fan(p5, p50, p95, out_path: str = "monte_carlo_fan.png",
                          title: str = "Monte Carlo Portfolio Value — 10,000 Paths") -> str:
    p5, p50, p95 = _to_series(p5).values, _to_series(p50).values, _to_series(p95).values
    if len(p50) < 2:
        return _placeholder(out_path, title, "Monte Carlo percentile paths were empty or too short.")
    try:
        n = min(len(p5), len(p50), len(p95))
        x = np.arange(n)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(x, p5[:n], p95[:n], color=PALETTE["primary"], alpha=0.15, label="5th–95th percentile")
        ax.plot(x, p50[:n], color=PALETTE["primary"], lw=2, label="Median path")
        ax.plot(x, p5[:n], color=PALETTE["primary"], lw=0.8, alpha=0.6)
        ax.plot(x, p95[:n], color=PALETTE["primary"], lw=0.8, alpha=0.6)
        ax.set_xlabel("Trading days ahead")
        ax.set_ylabel("Portfolio value (₹)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(loc="upper left", frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_monte_carlo_fan failed (%s)", e)
        return _placeholder(out_path, title, str(e))


# ─────────────────────────── regime / gating charts ─────────────────────────

def plot_regime_timeline(regime_history: list[dict], out_path: str = "regime_timeline.png",
                          title: str = "HMM Regime Timeline") -> str:
    if not regime_history:
        return _placeholder(out_path, title, "No regime history supplied.")
    try:
        df = pd.DataFrame(regime_history)
        if "date" not in df.columns or "state" not in df.columns:
            return _placeholder(out_path, title, "regime_history missing 'date'/'state' keys.")
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        if df.empty:
            return _placeholder(out_path, title, "No parseable dates in regime_history.")
        fig, ax = plt.subplots(figsize=(11, 2.2))
        for _, row in df.iterrows():
            ax.axvspan(row["date"], row["date"] + pd.Timedelta(days=1),
                       color=PALETTE.get(row["state"], "#9e9e9e"), alpha=0.85)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
        ax.set_title(title, fontsize=13, fontweight="bold")
        handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[s]) for s in ["bull", "bear", "high_vol", "ranging"]]
        ax.legend(handles, ["Bull", "Bear", "High-Vol", "Ranging"], loc="upper center",
                  bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False)
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_regime_timeline failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_gate_utilization(gate_diagnostics: dict, out_path: str = "gate_utilization.png",
                           title: str = "MoE Gate — Per-Expert Utilization") -> str:
    util = (gate_diagnostics or {}).get("per_expert_utilization")
    if not util:
        return _placeholder(out_path, title, "No gate_diagnostics.per_expert_utilization supplied.")
    try:
        n = min(len(util), len(EXPERT_NAMES))
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = [PALETTE["primary"] if v >= 1.0 / n * 0.5 else PALETTE["negative"] for v in util[:n]]
        ax.bar(EXPERT_NAMES[:n], util[:n], color=colors)
        ax.axhline(1.0 / n, color="#616161", ls="--", lw=1, label=f"Uniform ({1/n:.2f})")
        entropy = (gate_diagnostics or {}).get("normalised_entropy")
        collapsed = (gate_diagnostics or {}).get("collapsed")
        subtitle = f"Normalised entropy = {entropy:.3f}" if entropy is not None else ""
        if collapsed:
            subtitle += "  ⚠ COLLAPSE WARNING"
        ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Mean gate weight")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_gate_utilization failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_shap_waterfall(shap_data: dict[str, float], ticker: str = "", final_alpha: Optional[float] = None,
                         out_path: str = "shap_waterfall.png", top_n: int = 10) -> str:
    title = f"SHAP Waterfall — {ticker}" if ticker else "SHAP Waterfall"
    if not shap_data:
        return _placeholder(out_path, title, "No SHAP values supplied for this stock.")
    try:
        items = sorted(shap_data.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
        items = items[::-1]
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        colors = [PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in vals]
        fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(names))))
        ax.barh(names, vals, color=colors)
        ax.axvline(0, color="#616161", lw=0.8)
        subtitle = f"final_alpha = {final_alpha:.4f}" if final_alpha is not None else ""
        ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold")
        ax.set_xlabel("SHAP value (impact on predicted alpha)")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_shap_waterfall failed (%s)", e)
        return _placeholder(out_path, title, str(e))


# ─────────────────────────── robustness / calibration charts ───────────────

def plot_conformal_coverage(coverage_report: dict[str, dict], target_coverage: float = 0.90,
                             out_path: str = "conformal_coverage.png",
                             title: str = "Conformal Gate — Empirical Coverage by Regime") -> str:
    regimes = {r: d for r, d in (coverage_report or {}).items() if isinstance(d, dict) and d.get("coverage") is not None}
    if not regimes:
        return _placeholder(out_path, title, "No calibrated regimes with coverage data supplied.")
    try:
        names = list(regimes.keys())
        cov = [regimes[r]["coverage"] for r in names]
        n = [regimes[r].get("n", 0) for r in names]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = [PALETTE["positive"] if abs(c - target_coverage) <= 0.05 else PALETTE["negative"] for c in cov]
        bars = ax.bar(names, cov, color=colors)
        ax.axhline(target_coverage, color="#616161", ls="--", lw=1.2, label=f"Target ({target_coverage:.0%})")
        for bar, count in zip(bars, n):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"n={count}",
                    ha="center", fontsize=8, color="#616161")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Empirical coverage")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_conformal_coverage failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_ic_decay(ic_by_horizon: dict, out_path: str = "ic_decay.png",
                   title: str = "Information Coefficient Decay by Horizon") -> str:
    pairs = [(h, v) for h, v in (ic_by_horizon or {}).items() if v is not None]
    if not pairs:
        return _placeholder(out_path, title, "No non-null IC values across horizons.")
    try:
        pairs.sort(key=lambda hv: int(hv[0]) if str(hv[0]).isdigit() else hv[0])
        horizons = [str(h) for h, _ in pairs]
        ics = [v for _, v in pairs]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(horizons, ics, marker="o", color=PALETTE["primary"], lw=2)
        ax.axhline(0, color="#616161", lw=0.8)
        ax.axhline(0.05, color=PALETTE["positive"], ls=":", lw=1, label="IC = 0.05 (good signal)")
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_ylabel("Information Coefficient")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_ic_decay failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_ablation_bars(ablation_arms: dict[str, dict], metric: str = "sharpe_proxy",
                        out_path: str = "ablation_comparison.png",
                        title: str = "Ablation Study — Sharpe Proxy by Configuration") -> str:
    usable = {name: d.get(metric) for name, d in (ablation_arms or {}).items()
              if isinstance(d, dict) and d.get(metric) is not None}
    if not usable:
        # nifty_buy_and_hold uses "sharpe" not "sharpe_proxy" — fall back gracefully
        usable = {name: d.get("sharpe") for name, d in (ablation_arms or {}).items()
                  if isinstance(d, dict) and d.get("sharpe") is not None}
    if not usable:
        return _placeholder(out_path, title, "No ablation arms produced a usable metric.")
    try:
        names = list(usable.keys())
        vals = list(usable.values())
        colors = [PALETTE["primary"] if n == "full_model" else PALETTE["benchmark"] for n in names]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar([n.replace("_", "\n") for n in names], vals, color=colors)
        ax.axhline(0, color="#616161", lw=0.8)
        ax.set_ylabel(metric)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_ablation_bars failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_backtest_heatmap(periods: list[dict], out_path: str = "backtest_heatmap.png",
                           title: str = "Walk-Forward Backtest — Metric Heatmap by Period") -> str:
    if not periods:
        return _placeholder(out_path, title, "No backtest periods supplied.")
    try:
        df = pd.DataFrame(periods)
        cols = [c for c in ["strategy_return", "alpha", "sharpe", "sortino", "calmar", "max_drawdown", "ic"]
                if c in df.columns]
        if not cols or "start" not in df.columns:
            return _placeholder(out_path, title, "Backtest periods missing expected metric columns.")
        mat = df[cols].values.astype(np.float64)
        fig, ax = plt.subplots(figsize=(max(6, len(cols) * 1.3), max(2.5, 0.5 * len(df))))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=30, ha="right")
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df["start"].astype(str))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7)
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_backtest_heatmap failed (%s)", e)
        return _placeholder(out_path, title, str(e))


def plot_alpha_signal_table(signals: list[dict], out_path: str = "alpha_signals.png",
                             top_n: int = 15, title: str = "Top Alpha Signals by Expert") -> str:
    if not signals:
        return _placeholder(out_path, title, "No alpha signals supplied.")
    try:
        df = pd.DataFrame(signals).sort_values("final_alpha", ascending=False).head(top_n)
        cols = ["ticker", "kan_alpha", "lgbm_alpha", "patchtst_alpha", "il_alpha", "gnn_alpha", "final_alpha"]
        cols = [c for c in cols if c in df.columns]
        fig, ax = plt.subplots(figsize=(10, max(3, 0.4 * len(df))))
        ax.axis("off")
        tbl = ax.table(cellText=np.round(df[cols[1:]].values, 4), rowLabels=df[cols[0]].values,
                        colLabels=[c.replace("_alpha", "").upper() for c in cols[1:]],
                        loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 1.4)
        for j, c in enumerate(cols[1:]):
            for i in range(len(df)):
                v = df[c].values[i]
                cell = tbl[i + 1, j]
                cell.set_facecolor(PALETTE["positive"] if v > 0 else PALETTE["negative"])
                cell.set_alpha(min(0.15 + abs(v) * 4, 0.6))
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        return _safe_savefig(fig, out_path)
    except Exception as e:
        logger.warning("plot_alpha_signal_table failed (%s)", e)
        return _placeholder(out_path, title, str(e))

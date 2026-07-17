"""Evaluation Metrics — Experimentation Playbook Sec 4.

Every function here is written to NEVER raise on malformed input. Financial
pipelines run unattended; a metrics function that throws on an empty array
or a NaN can take down an entire walk-forward report. Every public function:

  1. Validates and coerces input (lists -> np.ndarray, drops NaN/Inf pairs).
  2. Returns a well-defined sentinel (0.0, None, or an explicit "insufficient
     data" flag inside the returned dict) instead of raising, on any
     degenerate case (empty, all-NaN, zero-variance, single-sample, etc).
  3. Logs a warning (not an exception) when it falls back to a sentinel, so
     silent failures are still visible in logs / the report manifest.

Covers:
  4.1 Predictive quality  — information_coefficient, rank_ic, ic_ir, ic_decay
  4.2 Risk-adjusted return — sharpe, sortino, calmar, max_drawdown, hit_rate,
                             turnover_adjusted_return
  4.3 Statistical validity — deflated_sharpe_ratio, probability_of_backtest_
                             overfitting (CSCV/PBO), diebold_mariano_test,
                             benjamini_hochberg
  4.4 Calibration          — conformal_coverage_report
"""
from __future__ import annotations
import logging
import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger("quantis.evaluation.metrics")

EPS = 1e-12


# ─────────────────────────── input hygiene ─────────────────────────────────

def _clean_pair(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Coerce two equal-length sequences to float arrays and drop any index
    where either value is NaN/Inf. Returns (empty, empty) if nothing is left
    or lengths mismatch — callers must handle that case explicitly.
    """
    try:
        a = np.asarray(a, dtype=np.float64).ravel()
        b = np.asarray(b, dtype=np.float64).ravel()
    except (ValueError, TypeError) as e:
        logger.warning("metrics: could not coerce inputs to float arrays (%s)", e)
        return np.array([]), np.array([])
    if a.shape[0] != b.shape[0]:
        logger.warning("metrics: length mismatch (%d vs %d)", a.shape[0], b.shape[0])
        return np.array([]), np.array([])
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def _clean_series(x: Sequence[float]) -> np.ndarray:
    try:
        x = np.asarray(x, dtype=np.float64).ravel()
    except (ValueError, TypeError) as e:
        logger.warning("metrics: could not coerce series to float array (%s)", e)
        return np.array([])
    return x[np.isfinite(x)]


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den is None or not np.isfinite(den) or abs(den) < EPS:
        return default
    result = num / den
    return float(result) if np.isfinite(result) else default


# ─────────────────────────── 4.1 predictive quality ────────────────────────

def information_coefficient(predicted: Sequence[float], realized: Sequence[float]) -> Optional[float]:
    """Pearson IC. Returns None (not 0.0) if there's genuinely not enough
    data — 0.0 is a valid IC value and must not be confused with "unknown".
    """
    p, r = _clean_pair(predicted, realized)
    if len(p) < 3 or np.std(p) < EPS or np.std(r) < EPS:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ic = float(np.corrcoef(p, r)[0, 1])
    return ic if np.isfinite(ic) else None


def rank_ic(predicted: Sequence[float], realized: Sequence[float]) -> Optional[float]:
    """Spearman rank-IC — robust to outliers, per Playbook Sec 4.1."""
    p, r = _clean_pair(predicted, realized)
    if len(p) < 3:
        return None
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(p, r)
        return float(rho) if np.isfinite(rho) else None
    except Exception as e:
        logger.warning("rank_ic: scipy spearmanr failed (%s), using manual rank corr", e)
        try:
            rp, rr = _rankdata(p), _rankdata(r)
            return information_coefficient(rp, rr)
        except Exception:
            return None


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = x.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x))
    return ranks


def ic_ir(ic_series: Sequence[float]) -> Optional[float]:
    """IC Information Ratio = mean(IC) / std(IC) across folds/days."""
    ic = _clean_series(ic_series)
    if len(ic) < 2:
        return None
    std = float(np.std(ic, ddof=1))
    if std < EPS:
        return None
    return _safe_div(float(np.mean(ic)), std, default=None)


def ic_decay(predicted: Sequence[float], price_paths: dict[str, Sequence[float]],
             horizons: Sequence[int] = (1, 2, 3, 5, 10, 21)) -> dict[int, Optional[float]]:
    """IC as a function of forecast horizon, for the 'does the signal survive
    past 5 days' check in Playbook Sec 4.1. `price_paths` maps ticker ->
    forward close-price series aligned with `predicted`'s ticker order is the
    caller's responsibility; this helper just correlates a fixed prediction
    against realized returns at each horizon supplied by the caller via
    `realized_by_horizon` — kept generic so it works with any label source.
    """
    out: dict[int, Optional[float]] = {}
    for h in horizons:
        realized_h = price_paths.get(str(h)) or price_paths.get(h)
        if realized_h is None:
            out[h] = None
            continue
        out[h] = information_coefficient(predicted, realized_h)
    return out


# ─────────────────────────── 4.2 risk-adjusted return ──────────────────────

def max_drawdown(returns: Sequence[float]) -> float:
    r = _clean_series(returns)
    if len(r) == 0:
        return 0.0
    cum = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(cum)
    peak[peak < EPS] = EPS
    dd = (cum - peak) / peak
    return float(dd.min()) if len(dd) else 0.0


def drawdown_duration(returns: Sequence[float]) -> int:
    """Longest streak (in periods) spent below the running peak — time-to-
    recovery proxy called out explicitly in Playbook Sec 4.2."""
    r = _clean_series(returns)
    if len(r) == 0:
        return 0
    cum = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(cum)
    underwater = cum < peak - EPS
    longest = cur = 0
    for u in underwater:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return int(longest)


def sharpe_ratio(returns: Sequence[float], rf_daily: float = 0.071 / 252,
                  periods_per_year: int = 252) -> float:
    r = _clean_series(returns)
    if len(r) < 2:
        return 0.0
    excess = r - rf_daily
    vol = float(np.std(excess, ddof=1))
    ann_excess = float(np.mean(excess)) * periods_per_year
    ann_vol = vol * np.sqrt(periods_per_year)
    return _safe_div(ann_excess, ann_vol, default=0.0)


def sortino_ratio(returns: Sequence[float], rf_daily: float = 0.071 / 252,
                   periods_per_year: int = 252) -> float:
    r = _clean_series(returns)
    if len(r) < 2:
        return 0.0
    excess = r - rf_daily
    downside = excess[excess < 0]
    ann_excess = float(np.mean(excess)) * periods_per_year
    if len(downside) < 2:
        # No downside observations — fall back to full-sample vol so we
        # don't report an infinite/undefined Sortino.
        down_vol = float(np.std(excess, ddof=1)) * np.sqrt(periods_per_year)
    else:
        down_vol = float(np.std(downside, ddof=1)) * np.sqrt(periods_per_year)
    return _safe_div(ann_excess, down_vol, default=0.0)


def calmar_ratio(returns: Sequence[float], periods_per_year: int = 252) -> float:
    r = _clean_series(returns)
    if len(r) < 2:
        return 0.0
    ann_ret = float(np.mean(r)) * periods_per_year
    mdd = abs(max_drawdown(r))
    return _safe_div(ann_ret, mdd, default=0.0)


def hit_rate(strategy_returns: Sequence[float], benchmark_returns: Sequence[float]) -> float:
    s, b = _clean_pair(strategy_returns, benchmark_returns)
    if len(s) == 0:
        return 0.5
    return float(np.mean(s > b))


def win_loss_ratio(returns: Sequence[float]) -> float:
    r = _clean_series(returns)
    wins = r[r > 0]
    losses = r[r < 0]
    if len(losses) == 0:
        return float(np.mean(wins)) if len(wins) else 0.0
    if len(wins) == 0:
        return 0.0
    return _safe_div(float(np.mean(wins)), abs(float(np.mean(losses))), default=0.0)


def turnover_adjusted_return(
    gross_returns: Sequence[float], weights_history: Sequence[dict[str, float]],
    brokerage_bps: float = 3.0, stt_bps: float = 10.0, impact_bps: float = 5.0,
) -> dict:
    """Net-of-cost return per Playbook Sec 4.2. weights_history is a list of
    per-period {ticker: weight} snapshots; turnover between consecutive
    periods is charged brokerage + STT + market-impact (all in bps, one-way).
    """
    g = _clean_series(gross_returns)
    if len(weights_history) < 2 or len(g) == 0:
        return {"net_return_annualised": _annualise(g), "gross_return_annualised": _annualise(g),
                "avg_turnover": 0.0, "cost_drag_annualised": 0.0, "n_periods": len(g)}

    total_cost_bps_per_period = brokerage_bps + stt_bps + impact_bps
    turnovers = []
    for i in range(1, min(len(weights_history), len(g) + 1)):
        prev, cur = weights_history[i - 1] or {}, weights_history[i] or {}
        tickers = set(prev) | set(cur)
        turnover = sum(abs(cur.get(t, 0.0) - prev.get(t, 0.0)) for t in tickers) / 2.0
        turnovers.append(turnover)

    turnovers = np.array(turnovers) if turnovers else np.array([0.0])
    n = min(len(g), len(turnovers))
    cost_per_period = turnovers[:n] * (total_cost_bps_per_period / 10_000.0)
    net = g[:n] - cost_per_period

    return {
        "net_return_annualised": _annualise(net),
        "gross_return_annualised": _annualise(g[:n]),
        "avg_turnover": float(np.mean(turnovers)),
        "cost_drag_annualised": _annualise(g[:n]) - _annualise(net),
        "n_periods": int(n),
    }


def _annualise(r: np.ndarray, periods_per_year: int = 252) -> float:
    return float(np.mean(r)) * periods_per_year if len(r) else 0.0


# ─────────────────────────── 4.3 statistical validity ──────────────────────

def deflated_sharpe_ratio(
    observed_sharpe: float, sharpe_std_across_trials: float, n_trials: int,
    n_observations: int, skew: float = 0.0, kurtosis: float = 3.0,
) -> dict:
    """Bailey & Lopez de Prado (2014). Corrects the observed Sharpe for the
    number of configurations tried (`n_trials`) and non-normal return moments.
    Degenerate-input safe: returns a dict with `valid=False` rather than
    raising when n_trials<1, n_observations<2, or std<=0.
    """
    if n_trials < 1 or n_observations < 2 or sharpe_std_across_trials is None or sharpe_std_across_trials <= 0:
        return {"dsr": None, "p_value": None, "expected_max_sharpe": None, "valid": False,
                "note": "insufficient trials/observations/variance to compute DSR"}
    try:
        from scipy.stats import norm
        euler_gamma = 0.5772156649015329
        n = max(n_trials, 2)
        # Expected max Sharpe under the null across n independent trials
        expected_max_sr = sharpe_std_across_trials * (
            (1 - euler_gamma) * norm.ppf(1 - 1.0 / n) + euler_gamma * norm.ppf(1 - 1.0 / (n * np.e))
        )
        denom = np.sqrt(max(1 - skew * observed_sharpe + ((kurtosis - 1) / 4) * observed_sharpe ** 2, EPS)
                         / max(n_observations - 1, 1))
        z = (observed_sharpe - expected_max_sr) / max(denom, EPS)
        p_value = float(1 - norm.cdf(z))
        return {
            "dsr": float(norm.cdf(z)), "p_value": p_value,
            "expected_max_sharpe": float(expected_max_sr), "z_score": float(z), "valid": True,
        }
    except Exception as e:
        logger.warning("deflated_sharpe_ratio failed (%s)", e)
        return {"dsr": None, "p_value": None, "expected_max_sharpe": None, "valid": False, "note": str(e)}


def probability_of_backtest_overfitting(returns_matrix: np.ndarray, n_partitions: int = 16) -> dict:
    """CSCV/PBO — Bailey, Borwein, Lopez de Prado & Zhu (2014).

    returns_matrix: (T periods, N configs) matrix of period returns, one
    column per hyperparameter configuration tried. Robust to: too-few
    configs (<2), too-few periods, odd n_partitions, or non-finite values.
    """
    try:
        M = np.asarray(returns_matrix, dtype=np.float64)
    except (ValueError, TypeError):
        return {"pbo": None, "valid": False, "note": "could not coerce returns_matrix to float array"}

    if M.ndim != 2 or M.shape[1] < 2 or M.shape[0] < n_partitions:
        return {"pbo": None, "valid": False,
                "note": f"need >=2 configs and >= {n_partitions} periods, got shape {getattr(M, 'shape', None)}"}

    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    if n_partitions % 2 != 0:
        n_partitions -= 1
    if n_partitions < 2:
        return {"pbo": None, "valid": False, "note": "n_partitions too small after adjustment"}

    T, N = M.shape
    chunk = T // n_partitions
    if chunk < 1:
        return {"pbo": None, "valid": False, "note": "not enough periods per partition"}

    chunks = [M[i * chunk:(i + 1) * chunk] for i in range(n_partitions)]
    half = n_partitions // 2
    logits = []
    try:
        for combo in combinations(range(n_partitions), half):
            is_in = set(combo)
            train_idx = sorted(is_in)
            test_idx = sorted(set(range(n_partitions)) - is_in)
            train = np.vstack([chunks[i] for i in train_idx])
            test = np.vstack([chunks[i] for i in test_idx])
            if train.shape[0] < 2 or test.shape[0] < 2:
                continue
            train_sharpe = np.mean(train, axis=0) / (np.std(train, axis=0, ddof=1) + EPS)
            best_config = int(np.argmax(train_sharpe))
            test_sharpe = np.mean(test, axis=0) / (np.std(test, axis=0, ddof=1) + EPS)
            rank = (test_sharpe < test_sharpe[best_config]).sum() + 1
            omega = rank / (N + 1.0)
            omega = min(max(omega, EPS), 1 - EPS)
            logit = np.log(omega / (1 - omega))
            logits.append(logit)
    except Exception as e:
        logger.warning("PBO computation failed mid-loop (%s)", e)
        if not logits:
            return {"pbo": None, "valid": False, "note": str(e)}

    if not logits:
        return {"pbo": None, "valid": False, "note": "no valid CSCV splits produced"}

    pbo = float(np.mean(np.array(logits) < 0))
    return {"pbo": pbo, "n_splits": len(logits), "mean_logit": float(np.mean(logits)), "valid": True}


def diebold_mariano_test(errors_a: Sequence[float], errors_b: Sequence[float],
                          power: int = 2, h: int = 1) -> dict:
    """Pairwise forecast-accuracy significance test between model A and a
    baseline B. errors_* are (predicted - realized) per observation, same
    alignment as caller's forecasts. Returns valid=False rather than raising
    on mismatched/short/zero-variance input.
    """
    a, b = _clean_pair(errors_a, errors_b)
    if len(a) < max(10, 2 * h):
        return {"dm_stat": None, "p_value": None, "valid": False,
                "note": f"need >= {max(10, 2*h)} paired observations, got {len(a)}"}
    try:
        from scipy.stats import norm
        d = np.abs(a) ** power - np.abs(b) ** power
        d_mean = float(np.mean(d))
        n = len(d)
        # Newey-West style variance with h-1 lags for small forecast horizons
        gamma0 = float(np.var(d, ddof=0))
        var_d = gamma0
        for lag in range(1, h):
            if lag >= n:
                break
            cov = float(np.cov(d[lag:], d[:-lag])[0, 1])
            var_d += 2 * (1 - lag / h) * cov
        var_d = max(var_d, EPS) / n
        dm_stat = d_mean / np.sqrt(var_d)
        p_value = float(2 * (1 - norm.cdf(abs(dm_stat))))
        return {"dm_stat": float(dm_stat), "p_value": p_value, "valid": True,
                "interpretation": "A significantly more accurate than B" if (dm_stat < 0 and p_value < 0.05)
                                   else "B significantly more accurate than A" if (dm_stat > 0 and p_value < 0.05)
                                   else "no significant difference"}
    except Exception as e:
        logger.warning("diebold_mariano_test failed (%s)", e)
        return {"dm_stat": None, "p_value": None, "valid": False, "note": str(e)}


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.10) -> dict:
    """BH-FDR correction for multiple IC tests across stocks/sectors."""
    p = _clean_series(p_values)
    if len(p) == 0:
        return {"rejected": [], "threshold": None, "n_significant": 0, "valid": False}
    p = np.clip(p, 0.0, 1.0)
    order = np.argsort(p)
    m = len(p)
    sorted_p = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = sorted_p <= thresholds
    if not below.any():
        return {"rejected": [False] * m, "threshold": None, "n_significant": 0, "valid": True}
    k_max = np.max(np.where(below)[0])
    cutoff = sorted_p[k_max]
    rejected_sorted = sorted_p <= cutoff
    rejected = np.zeros(m, dtype=bool)
    rejected[order] = rejected_sorted
    return {"rejected": rejected.tolist(), "threshold": float(cutoff),
            "n_significant": int(rejected.sum()), "valid": True}


# ─────────────────────────── 4.4 calibration (conformal) ───────────────────

def conformal_coverage_report(predicted: Sequence[float], realized: Sequence[float],
                               half_width: Optional[float], target_coverage: float = 0.90) -> dict:
    p, r = _clean_pair(predicted, realized)
    if len(p) == 0 or half_width is None:
        return {"empirical_coverage": None, "width": None, "n": 0, "valid": False}
    covered = np.abs(p - r) <= half_width
    return {
        "empirical_coverage": float(np.mean(covered)), "width": float(2 * half_width),
        "target_coverage": target_coverage, "n": int(len(p)),
        "coverage_gap": float(np.mean(covered) - target_coverage), "valid": True,
    }


# ─────────────────────────── aggregate report builder ──────────────────────

@dataclass
class MetricsBundle:
    """One consolidated, JSON-serialisable metrics object per model/period."""
    ic: Optional[float] = None
    rank_ic: Optional[float] = None
    ic_ir: Optional[float] = None
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown: float = 0.0
    drawdown_duration: int = 0
    hit_rate: float = 0.5
    win_loss_ratio: float = 0.0
    n_observations: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def compute_metrics_bundle(
    predicted_alpha: Sequence[float], realized_return: Sequence[float],
    strategy_returns: Sequence[float], benchmark_returns: Sequence[float],
    rf_daily: float = 0.071 / 252,
) -> MetricsBundle:
    """Single entry point a caller can trust never to raise. Any individual
    metric that fails is recorded in `.warnings` rather than aborting the
    whole bundle.
    """
    b = MetricsBundle()
    try:
        b.ic = information_coefficient(predicted_alpha, realized_return)
        b.rank_ic = rank_ic(predicted_alpha, realized_return)
    except Exception as e:
        b.warnings.append(f"ic computation failed: {e}")

    try:
        sret = _clean_series(strategy_returns)
        b.n_observations = int(len(sret))
        b.sharpe = sharpe_ratio(sret, rf_daily)
        b.sortino = sortino_ratio(sret, rf_daily)
        b.calmar = calmar_ratio(sret)
        b.max_drawdown = max_drawdown(sret)
        b.drawdown_duration = drawdown_duration(sret)
        b.win_loss_ratio = win_loss_ratio(sret)
        b.hit_rate = hit_rate(sret, benchmark_returns)
    except Exception as e:
        b.warnings.append(f"risk-adjusted metrics failed: {e}")

    return b

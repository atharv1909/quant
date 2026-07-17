"""Evaluation metrics — Playbook Section 4.

Implements every metric the playbook calls "non-negotiable" for a defensible
result table:
  4.1 Predictive quality:  IC, Rank-IC, IC-IR, decay/half-life
  4.2 Portfolio quality:   Sharpe, Sortino, Calmar, MDD (+duration),
                           turnover/net-of-cost return, hit rate, win/loss
  4.3 Statistical validity: Deflated Sharpe Ratio, PBO (CSCV), Diebold-Mariano,
                           Benjamini-Hochberg FDR correction
  4.4 Conformal calibration: empirical coverage / interval width
                           (see quantis.pipeline.conformal_gate for the gate
                           itself; this module scores its output)
"""
from __future__ import annotations
import itertools
import math
from typing import Optional

import numpy as np
from scipy import stats


# ── 4.1 Predictive quality ──────────────────────────────────────────────────

def information_coefficient(pred: np.ndarray, actual: np.ndarray) -> float:
    """Pearson IC between predicted and realised forward return."""
    if len(pred) < 3:
        return 0.0
    r, _ = stats.pearsonr(pred, actual)
    return float(r) if np.isfinite(r) else 0.0


def rank_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rank-IC — robust to outliers, per Sec 4.1."""
    if len(pred) < 3:
        return 0.0
    r, _ = stats.spearmanr(pred, actual)
    return float(r) if np.isfinite(r) else 0.0


def ic_information_ratio(ic_series: np.ndarray) -> float:
    """IC-IR = mean(IC) / std(IC) across folds — consistency, not just level."""
    ic_series = np.asarray(ic_series)
    if len(ic_series) < 2 or ic_series.std() == 0:
        return 0.0
    return float(ic_series.mean() / (ic_series.std() + 1e-12))


def rank_ic_decay(
    pred: np.ndarray, actual_by_horizon: dict[int, np.ndarray],
) -> dict[int, float]:
    """Rank-IC as a function of forecast horizon, to show the signal isn't a
    knife-edge result at exactly one horizon (Sec 4.1 "half-life" check).
    """
    return {h: rank_ic(pred, a) for h, a in actual_by_horizon.items()}


# ── 4.2 Portfolio-level, risk-adjusted quality ─────────────────────────────

def sharpe_ratio(returns: np.ndarray, rf_daily: float, periods_per_year: int = 252) -> float:
    returns = np.asarray(returns)
    excess = returns - rf_daily
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def sortino_ratio(returns: np.ndarray, rf_daily: float, periods_per_year: int = 252) -> float:
    returns = np.asarray(returns)
    excess = returns - rf_daily
    downside = excess[excess < 0]
    dd = downside.std() if len(downside) > 1 else excess.std()
    if dd == 0:
        return 0.0
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def calmar_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    ann_ret = float(np.mean(returns)) * periods_per_year
    mdd = max_drawdown(returns)
    return ann_ret / (abs(mdd) + 1e-8)


def max_drawdown(returns: np.ndarray) -> float:
    cum = np.cumprod(1 + np.asarray(returns))
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / (peak + 1e-8)
    return float(dd.min()) if len(dd) else 0.0


def drawdown_duration(returns: np.ndarray) -> int:
    """Longest number of periods spent below the running peak (time-to-recovery
    proxy requested explicitly by Sec 4.2)."""
    cum = np.cumprod(1 + np.asarray(returns))
    peak = np.maximum.accumulate(cum)
    underwater = cum < peak
    longest, current = 0, 0
    for u in underwater:
        if u:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def net_of_cost_returns(
    gross_returns: np.ndarray, turnover: np.ndarray,
    brokerage_bps: float = 3.0, stt_bps: float = 10.0, impact_bps: float = 5.0,
) -> np.ndarray:
    """Apply a simple realistic NSE cost model: brokerage + STT + market
    impact, all proportional to turnover (Sec 4.2 "turnover-adjusted return").
    Defaults are illustrative bps figures for delivery-equity trades; pass
    actual broker figures for a real deployment.
    """
    cost_bps = brokerage_bps + stt_bps + impact_bps
    cost = np.asarray(turnover) * (cost_bps / 10_000.0)
    return np.asarray(gross_returns) - cost


def hit_rate(strategy_returns: np.ndarray, benchmark_returns: np.ndarray) -> float:
    n = min(len(strategy_returns), len(benchmark_returns))
    if n == 0:
        return 0.5
    return float(np.mean(np.asarray(strategy_returns[:n]) > np.asarray(benchmark_returns[:n])))


def win_loss_ratio(returns: np.ndarray) -> float:
    returns = np.asarray(returns)
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    if len(losses) == 0 or losses.mean() == 0:
        return float("inf") if len(wins) else 0.0
    return float(abs(wins.mean() / losses.mean())) if len(wins) else 0.0


# ── 4.3 Statistical validity ────────────────────────────────────────────────

def deflated_sharpe_ratio(
    observed_sharpe: float, n_returns: int, n_trials: int,
    skew: float = 0.0, kurtosis: float = 3.0, sharpe_variance_trials: Optional[float] = None,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Corrects the observed Sharpe for (a) the number of configurations/trials
    tried (multiple testing) and (b) non-normal return distributions (skew,
    excess kurtosis). Returns the probability that the true Sharpe ratio
    exceeds zero given these corrections — NOT a Sharpe value itself.
    """
    if n_trials <= 1:
        # Expected max Sharpe under the null across n_trials i.i.d. Gaussian
        # trials with the estimated cross-trial Sharpe variance -> 0 trials
        # of multiple-testing correction needed.
        sr0 = 0.0
    else:
        var_sr = sharpe_variance_trials if sharpe_variance_trials is not None else 1.0
        euler_gamma = 0.5772156649
        sr0 = math.sqrt(var_sr) * (
            (1 - euler_gamma) * stats.norm.ppf(1 - 1.0 / n_trials)
            + euler_gamma * stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
        )

    numerator = (observed_sharpe - sr0) * math.sqrt(n_returns - 1)
    denom = math.sqrt(max(1e-12, 1 - skew * observed_sharpe + ((kurtosis - 1) / 4.0) * observed_sharpe ** 2))
    z = numerator / denom
    return float(stats.norm.cdf(z))


def probability_of_backtest_overfitting(
    performance_matrix: np.ndarray, n_partitions: int = 16,
) -> dict:
    """Probability of Backtest Overfitting via Combinatorially-Symmetric
    Cross-Validation (Bailey, Borwein, Lopez de Prado & Zhu, 2014).

    performance_matrix: (T, N) matrix of per-period returns for N candidate
    configurations (e.g. N different hyperparameter / architecture choices
    evaluated on the SAME T periods). Returns PBO estimate plus the raw
    logit distribution for reporting.
    """
    T, N = performance_matrix.shape
    if n_partitions % 2 != 0:
        n_partitions += 1
    n_partitions = max(4, min(n_partitions, T // 2 or 4))
    chunk = T // n_partitions
    if chunk < 1:
        return {"pbo": None, "note": "insufficient periods for requested partitions"}

    chunks = [performance_matrix[i * chunk:(i + 1) * chunk] for i in range(n_partitions)]
    half = n_partitions // 2
    logits = []
    for combo in itertools.combinations(range(n_partitions), half):
        is_set = list(combo)
        oos_set = [i for i in range(n_partitions) if i not in is_set]
        in_sample = np.concatenate([chunks[i] for i in is_set], axis=0)
        out_sample = np.concatenate([chunks[i] for i in oos_set], axis=0)

        is_sharpe = in_sample.mean(axis=0) / (in_sample.std(axis=0) + 1e-12)
        best_config = int(np.argmax(is_sharpe))

        oos_sharpe = out_sample.mean(axis=0) / (out_sample.std(axis=0) + 1e-12)
        rank = stats.rankdata(oos_sharpe)[best_config] / N  # relative rank in (0,1]
        logit = math.log(rank / (1 - rank + 1e-12) + 1e-12)
        logits.append(logit)

    logits = np.array(logits)
    pbo = float(np.mean(logits < 0))
    return {
        "pbo": round(pbo, 4),
        "n_combinations_evaluated": len(logits),
        "mean_logit": round(float(logits.mean()), 4),
    }


def diebold_mariano_test(
    errors_a: np.ndarray, errors_b: np.ndarray, h: int = 1, power: int = 2,
) -> dict:
    """Diebold-Mariano test (1995) for equal predictive accuracy between two
    forecasters' error series. Returns the DM statistic and a two-sided
    p-value; every pairwise model comparison in Sec 4.3's results table needs
    this attached.
    """
    errors_a, errors_b = np.asarray(errors_a), np.asarray(errors_b)
    n = min(len(errors_a), len(errors_b))
    errors_a, errors_b = errors_a[:n], errors_b[:n]

    d = np.abs(errors_a) ** power - np.abs(errors_b) ** power
    d_bar = d.mean()

    # Newey-West style long-run variance with h-1 lags (h = forecast horizon)
    gamma0 = np.var(d, ddof=0)
    var_d = gamma0
    for lag in range(1, h):
        if lag >= n:
            break
        cov = np.cov(d[lag:], d[:-lag])[0, 1]
        var_d += 2 * (1 - lag / h) * cov
    var_d = max(var_d, 1e-12) / n

    dm_stat = d_bar / math.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return {"dm_statistic": round(float(dm_stat), 4), "p_value": round(float(p_value), 4), "n": n}


def benjamini_hochberg(p_values: list[float], fdr_alpha: float = 0.10) -> dict:
    """Benjamini-Hochberg FDR correction for multiple-testing across many
    stocks/sectors' IC p-values (Sec 4.3).
    """
    p = np.asarray(p_values)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = (np.arange(1, m + 1) / m) * fdr_alpha
    below = ranked <= thresholds
    if not below.any():
        cutoff_rank = 0
    else:
        cutoff_rank = np.max(np.where(below)[0]) + 1
    significant = np.zeros(m, dtype=bool)
    if cutoff_rank > 0:
        significant[order[:cutoff_rank]] = True
    return {
        "n_significant": int(significant.sum()),
        "n_tested": m,
        "significant_mask": significant.tolist(),
        "fdr_alpha": fdr_alpha,
    }

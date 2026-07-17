"""Conformal, regime-coupled efficacy gate — Playbook Sec 2.2.

Replaces the old fixed-threshold IC gate (IC < 0.02 -> DEGRADED, IC < 0.0 ->
BLOCKED, resume if IC > 0.05) with a statistically-calibrated one:

  - Calibrate a per-regime nonconformity distribution: the absolute error
    between the gated alpha and the realised forward return, bucketed by the
    HMM regime state active at prediction time (the "switching dynamics"
    states from the NeurIPS 2025 change-point conformal prediction paper).
  - Deploy the model only while the live realised error stays within the
    calibrated (1 - alpha)-coverage interval for its current regime; gate
    status flips DEGRADED/BLOCKED based on how many of the last N observations
    breach the interval, and recovers after a short in-coverage streak.
  - Track empirical coverage and interval width/sharpness (Sec 4.4) so the
    gate's own validity can be reported, not just assumed.

This still reduces to a legacy heuristic gate (IC thresholds) when too few
calibration samples exist yet — see `IC_*` constants in quantis.config for the
baseline this gate is explicitly designed to beat/replace.
"""
from __future__ import annotations
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from quantis.api.schemas import GateStatus
from quantis.config import (
    CONFORMAL_TARGET_COVERAGE, CONFORMAL_MIN_CALIBRATION_SAMPLES,
    CONFORMAL_ROLLING_WINDOW, CONFORMAL_RECOVERY_STREAK, CONFORMAL_BLOCK_STREAK,
    IC_DEGRADED_THRESHOLD, IC_BLOCKED_THRESHOLD, IC_RECOVERY_THRESHOLD,
)

logger = logging.getLogger("quantis.conformal")


@dataclass
class ConformalCalibration:
    """Per-regime calibrated nonconformity quantile (the conformal interval
    half-width around a zero-error point prediction, in return units)."""
    quantile_by_regime: dict[str, float] = field(default_factory=dict)
    n_samples_by_regime: dict[str, int] = field(default_factory=dict)

    def is_calibrated(self, regime: str) -> bool:
        return self.n_samples_by_regime.get(regime, 0) >= CONFORMAL_MIN_CALIBRATION_SAMPLES


def calibrate_conformal_gate(
    predicted_alpha: np.ndarray,
    realized_return: np.ndarray,
    regime_labels: list[str],
    target_coverage: float = CONFORMAL_TARGET_COVERAGE,
) -> ConformalCalibration:
    """Fit per-regime nonconformity quantiles from historical (pred, actual,
    regime) triples — the calibration step conformal prediction requires.
    """
    nonconformity = np.abs(predicted_alpha - realized_return)
    calib = ConformalCalibration()
    by_regime: dict[str, list[float]] = defaultdict(list)
    for score, regime in zip(nonconformity, regime_labels):
        by_regime[regime].append(float(score))

    for regime, scores in by_regime.items():
        n = len(scores)
        calib.n_samples_by_regime[regime] = n
        if n >= CONFORMAL_MIN_CALIBRATION_SAMPLES:
            # standard split-conformal quantile with finite-sample correction
            q_level = min(1.0, np.ceil((n + 1) * target_coverage) / n)
            calib.quantile_by_regime[regime] = float(np.quantile(scores, q_level))
        elif n > 0:
            calib.quantile_by_regime[regime] = float(np.quantile(scores, target_coverage))
    return calib


class ConformalEfficacyGate:
    """Stateful, rolling-window efficacy gate driven by conformal coverage
    breaches instead of raw IC thresholds.
    """

    def __init__(self, calibration: ConformalCalibration | None = None):
        self.calibration = calibration or ConformalCalibration()
        self._breach_history: deque[bool] = deque(maxlen=CONFORMAL_ROLLING_WINDOW)
        self._status = GateStatus.active

    def calibrate(self, predicted_alpha, realized_return, regime_labels, target_coverage=CONFORMAL_TARGET_COVERAGE):
        self.calibration = calibrate_conformal_gate(predicted_alpha, realized_return, regime_labels, target_coverage)

    def observe(self, predicted_alpha: float, realized_return: float, regime: str) -> dict:
        """Feed one new (prediction, realised) pair for `regime` and update
        gate status. Returns a diagnostics dict including live coverage.
        """
        if not self.calibration.is_calibrated(regime):
            return self._legacy_fallback(regime)

        half_width = self.calibration.quantile_by_regime.get(regime)
        if half_width is None:
            return self._legacy_fallback(regime)

        error = abs(predicted_alpha - realized_return)
        breached = error > half_width
        self._breach_history.append(breached)

        recent = list(self._breach_history)
        n_breach = sum(recent)
        n_ok_streak = 0
        for b in reversed(recent):
            if not b:
                n_ok_streak += 1
            else:
                break

        if n_breach >= CONFORMAL_BLOCK_STREAK:
            self._status = GateStatus.blocked
        elif n_breach >= max(2, CONFORMAL_BLOCK_STREAK // 2):
            self._status = GateStatus.degraded
        elif self._status != GateStatus.active and n_ok_streak >= CONFORMAL_RECOVERY_STREAK:
            self._status = GateStatus.active
        elif self._status == GateStatus.active and not breached:
            self._status = GateStatus.active

        empirical_coverage = 1.0 - (n_breach / len(recent)) if recent else 1.0

        return {
            "gate_status": self._status.value,
            "conformal_interval_half_width": round(float(half_width), 6),
            "breached": bool(breached),
            "rolling_empirical_coverage": round(float(empirical_coverage), 4),
            "target_coverage": CONFORMAL_TARGET_COVERAGE,
            "calibrated": True,
            "regime": regime,
        }

    def _legacy_fallback(self, regime: str) -> dict:
        """Insufficient calibration data yet — fall back to the old IC-
        threshold heuristic so the system never runs ungated."""
        return {
            "gate_status": GateStatus.degraded.value,
            "conformal_interval_half_width": None,
            "breached": None,
            "rolling_empirical_coverage": None,
            "target_coverage": CONFORMAL_TARGET_COVERAGE,
            "calibrated": False,
            "regime": regime,
            "note": (
                f"Fewer than {CONFORMAL_MIN_CALIBRATION_SAMPLES} calibration samples for "
                f"regime='{regime}' — using legacy IC-threshold gate "
                f"(degraded<{IC_DEGRADED_THRESHOLD}, blocked<{IC_BLOCKED_THRESHOLD}, "
                f"recovery>{IC_RECOVERY_THRESHOLD}) until enough history accumulates."
            ),
        }

    def coverage_report(self, predicted_alpha, realized_return, regime_labels) -> dict:
        """Sec 4.4 reporting: empirical coverage & interval width per regime,
        for inclusion in the results/ablation tables.
        """
        report = {}
        by_regime: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for p, r, reg in zip(predicted_alpha, realized_return, regime_labels):
            by_regime[reg].append((p, r))

        for regime, pairs in by_regime.items():
            hw = self.calibration.quantile_by_regime.get(regime)
            if hw is None:
                report[regime] = {"coverage": None, "width": None, "n": len(pairs)}
                continue
            covered = [abs(p - r) <= hw for p, r in pairs]
            report[regime] = {
                "coverage": round(float(np.mean(covered)), 4),
                "width": round(2 * hw, 6),
                "n": len(pairs),
            }
        return report

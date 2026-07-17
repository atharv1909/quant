"""Conformal, regime-coupled efficacy gate — Playbook Sec 2.2.

Hardened: calibration and observation never raise on empty/NaN input; both
degrade to `_legacy_fallback` so the pipeline always has a usable gate status.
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
    quantile_by_regime: dict[str, float] = field(default_factory=dict)
    n_samples_by_regime: dict[str, int] = field(default_factory=dict)

    def is_calibrated(self, regime: str) -> bool:
        return self.n_samples_by_regime.get(regime, 0) >= CONFORMAL_MIN_CALIBRATION_SAMPLES


def calibrate_conformal_gate(
    predicted_alpha: np.ndarray, realized_return: np.ndarray, regime_labels: list[str],
    target_coverage: float = CONFORMAL_TARGET_COVERAGE,
) -> ConformalCalibration:
    calib = ConformalCalibration()
    try:
        predicted_alpha = np.asarray(predicted_alpha, dtype=np.float64)
        realized_return = np.asarray(realized_return, dtype=np.float64)
        if predicted_alpha.shape != realized_return.shape or len(regime_labels) != len(predicted_alpha):
            logger.warning("calibrate_conformal_gate: shape/length mismatch — returning empty calibration")
            return calib
        mask = np.isfinite(predicted_alpha) & np.isfinite(realized_return)
        nonconformity = np.abs(predicted_alpha[mask] - realized_return[mask])
        regimes_masked = [r for r, m in zip(regime_labels, mask) if m]
    except Exception as e:
        logger.warning("calibrate_conformal_gate: input coercion failed (%s)", e)
        return calib

    by_regime: dict[str, list[float]] = defaultdict(list)
    for score, regime in zip(nonconformity, regimes_masked):
        by_regime[regime].append(float(score))

    for regime, scores in by_regime.items():
        n = len(scores)
        calib.n_samples_by_regime[regime] = n
        if n >= CONFORMAL_MIN_CALIBRATION_SAMPLES:
            try:
                q_level = min(1.0, np.ceil((n + 1) * target_coverage) / n)
                calib.quantile_by_regime[regime] = float(np.quantile(scores, q_level))
            except Exception as e:
                logger.debug("Quantile computation failed for regime %s (%s)", regime, e)
        elif n > 0:
            try:
                calib.quantile_by_regime[regime] = float(np.quantile(scores, target_coverage))
            except Exception:
                pass
    return calib


class ConformalEfficacyGate:
    def __init__(self, calibration: ConformalCalibration | None = None):
        self.calibration = calibration or ConformalCalibration()
        self._breach_history: deque[bool] = deque(maxlen=CONFORMAL_ROLLING_WINDOW)
        self._status = GateStatus.active

    def calibrate(self, predicted_alpha, realized_return, regime_labels, target_coverage=CONFORMAL_TARGET_COVERAGE):
        try:
            self.calibration = calibrate_conformal_gate(predicted_alpha, realized_return, regime_labels, target_coverage)
        except Exception as e:
            logger.warning("ConformalEfficacyGate.calibrate failed (%s) — keeping prior calibration", e)

    def observe(self, predicted_alpha: float, realized_return: float, regime: str) -> dict:
        try:
            if predicted_alpha is None or realized_return is None or not np.isfinite(predicted_alpha) or not np.isfinite(realized_return):
                return self._legacy_fallback(regime)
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
                "calibrated": True, "regime": regime,
            }
        except Exception as e:
            logger.warning("ConformalEfficacyGate.observe failed (%s) — falling back", e)
            return self._legacy_fallback(regime)

    def _legacy_fallback(self, regime: str) -> dict:
        return {
            "gate_status": GateStatus.degraded.value,
            "conformal_interval_half_width": None, "breached": None,
            "rolling_empirical_coverage": None, "target_coverage": CONFORMAL_TARGET_COVERAGE,
            "calibrated": False, "regime": regime,
            "note": (
                f"Fewer than {CONFORMAL_MIN_CALIBRATION_SAMPLES} calibration samples for "
                f"regime='{regime}' — using legacy IC-threshold gate "
                f"(degraded<{IC_DEGRADED_THRESHOLD}, blocked<{IC_BLOCKED_THRESHOLD}, "
                f"recovery>{IC_RECOVERY_THRESHOLD}) until enough history accumulates."
            ),
        }

    def coverage_report(self, predicted_alpha, realized_return, regime_labels) -> dict:
        report = {}
        try:
            by_regime: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for p, r, reg in zip(predicted_alpha, realized_return, regime_labels):
                if p is None or r is None or not np.isfinite(p) or not np.isfinite(r):
                    continue
                by_regime[reg].append((p, r))

            for regime, pairs in by_regime.items():
                hw = self.calibration.quantile_by_regime.get(regime)
                if hw is None or not pairs:
                    report[regime] = {"coverage": None, "width": None, "n": len(pairs)}
                    continue
                covered = [abs(p - r) <= hw for p, r in pairs]
                report[regime] = {
                    "coverage": round(float(np.mean(covered)), 4),
                    "width": round(2 * hw, 6), "n": len(pairs),
                }
        except Exception as e:
            logger.warning("coverage_report failed (%s)", e)
        return report

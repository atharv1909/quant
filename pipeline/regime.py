"""HMM Regime Detector — loads pretrained hmm_regime.pkl or trains fresh.

Hardened: model load/predict/transmat access is fully guarded so a corrupt
checkpoint, a degenerate transition matrix, or a scaler/model mismatch
degrades to the rule-based `_fallback_regime` instead of raising.
"""
from __future__ import annotations
import logging
from typing import Optional

import numpy as np
import pandas as pd

from quantis.config import MODELS_DIR, KELLY_REGIME_FACTORS, HMM_N_COMPONENTS, HMM_N_ITER, HMM_N_INIT
from quantis.api.schemas import RegimeState, RegimeName, GateStatus

logger = logging.getLogger("quantis.hmm")

MODEL_PATH = MODELS_DIR / "hmm_regime.pkl"
STATE_LABELS = ["bull", "bear", "high_vol", "ranging"]


class RegimeDetector:
    def __init__(self):
        self.model = None
        self.scaler = None
        self._label_map: dict[int, str] = {}
        self._load_or_init()

    def _load_or_init(self):
        try:
            import joblib
            if MODEL_PATH.exists():
                saved = joblib.load(MODEL_PATH)
                if isinstance(saved, dict):
                    self.model = saved.get("model")
                    self.scaler = saved.get("scaler")
                    self._label_map = saved.get("label_map", {})
                else:
                    self.model = saved
                if self.model is not None:
                    logger.info("Loaded HMM regime model from %s", MODEL_PATH)
                    return
        except Exception as e:
            logger.warning("Failed to load HMM model (%s) — will train fresh", e)
        logger.info("No usable pretrained HMM found — will train on first data fetch")

    def _build_features(self, nifty_returns: pd.Series, india_vix: float = 15.0) -> np.ndarray:
        try:
            if nifty_returns is None:
                return np.array([[0.0, 0.15, 0.5, 0.0]])
            r = nifty_returns.dropna()
            if len(r) < 25:
                return np.array([[0.0, 0.15, 0.5, 0.0]])
            roll_ret = r.rolling(20).mean() * 252
            roll_vol = r.rolling(20).std() * np.sqrt(252)
            vol_dropna = roll_vol.dropna()
            vix_pct = float(np.percentile(vol_dropna, 70)) if len(vol_dropna) > 0 else 0.15
            vix_z = (india_vix - 15.0) / 5.0 if np.isfinite(india_vix) else 0.0
            X = pd.DataFrame({
                "roll_ret": roll_ret, "roll_vol": roll_vol,
                "vix_pct": vix_pct, "vix_z": vix_z,
            }).dropna().values
            return X if len(X) > 0 else np.array([[0.0, 0.15, 0.5, 0.0]])
        except Exception as e:
            logger.warning("_build_features failed (%s) — using neutral default", e)
            return np.array([[0.0, 0.15, 0.5, 0.0]])

    def fit(self, nifty_returns: pd.Series, india_vix: float = 15.0):
        try:
            from hmmlearn import hmm
            from sklearn.preprocessing import StandardScaler
            import joblib
        except ImportError as e:
            logger.error("hmmlearn/sklearn not available (%s) — regime detection will use fallback", e)
            return

        X = self._build_features(nifty_returns, india_vix)
        if len(X) < HMM_N_COMPONENTS * 5:
            logger.warning("Insufficient data for HMM training (%d rows)", len(X))
            return

        try:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        except Exception as e:
            logger.warning("HMM feature scaling failed (%s)", e)
            self.scaler = None
            return

        best_model, best_score = None, -np.inf
        for _ in range(HMM_N_INIT):
            try:
                model = hmm.GaussianHMM(
                    n_components=HMM_N_COMPONENTS, covariance_type="diag",
                    n_iter=HMM_N_ITER, random_state=np.random.randint(0, 9999),
                )
                model.fit(X_scaled)
                score = model.score(X_scaled)
                if np.isfinite(score) and score > best_score:
                    best_score, best_model = score, model
            except Exception as e:
                logger.debug("HMM init failed: %s", e)

        if best_model is None:
            logger.error("HMM training failed completely across all %d inits", HMM_N_INIT)
            return

        self.model = best_model
        try:
            means = best_model.means_[:, 0]
            order = np.argsort(means)[::-1]
            self._label_map = {}
            vol_col_exists = best_model.means_.shape[1] > 1
            mean_vol = np.mean(best_model.means_[:, 1]) if vol_col_exists else 0.0
            for rank, state_idx in enumerate(order):
                vol = best_model.means_[state_idx, 1] if vol_col_exists else 0.0
                if rank == 0:
                    lbl = "bull"
                elif rank == len(order) - 1:
                    lbl = "bear"
                elif vol > mean_vol:
                    lbl = "high_vol"
                else:
                    lbl = "ranging"
                self._label_map[state_idx] = lbl
        except Exception as e:
            logger.warning("HMM label mapping failed (%s) — defaulting to positional labels", e)
            self._label_map = {i: STATE_LABELS[i % len(STATE_LABELS)] for i in range(HMM_N_COMPONENTS)}

        try:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": self.model, "scaler": self.scaler, "label_map": self._label_map}, MODEL_PATH)
            logger.info("HMM model saved to %s", MODEL_PATH)
        except Exception as e:
            logger.warning("Failed to save HMM model (non-fatal): %s", e)

    def detect(self, nifty_returns: pd.Series, india_vix: float = 15.0,
               model_ic: float = 0.05) -> RegimeState:
        if self.model is None or self.scaler is None:
            try:
                logger.info("Training HMM regime detector...")
                self.fit(nifty_returns, india_vix)
            except Exception as e:
                logger.warning("HMM fit() raised unexpectedly (%s)", e)

        if self.model is None or self.scaler is None:
            return _fallback_regime(nifty_returns, model_ic)

        try:
            X = self._build_features(nifty_returns, india_vix)
            X_scaled = self.scaler.transform(X)
            state_seq = self.model.predict(X_scaled)
            if len(state_seq) == 0:
                return _fallback_regime(nifty_returns, model_ic)
            current_state = int(state_seq[-1])
            probs = self.model.predict_proba(X_scaled)[-1]
            if current_state >= len(probs):
                return _fallback_regime(nifty_returns, model_ic)

            state_label = self._label_map.get(current_state, "ranging")
            confidence = float(probs[current_state]) if np.isfinite(probs[current_state]) else 0.5
            trans_row = self.model.transmat_[current_state].tolist()
            ordered_probs = _reorder_probs(trans_row, self._label_map)

            kelly = KELLY_REGIME_FACTORS.get(state_label, 0.5)
            gate = _compute_gate_status(model_ic)

            return RegimeState(
                state=RegimeName(state_label), confidence=confidence, kelly_factor=kelly,
                model_ic=model_ic, gate_status=gate, transition_prob=ordered_probs,
            )
        except Exception as e:
            logger.warning("HMM detection failed (%s) — using fallback", e)
            return _fallback_regime(nifty_returns, model_ic)


def _reorder_probs(trans_row: list[float], label_map: dict[int, str]) -> list[float]:
    order = ["bull", "bear", "high_vol", "ranging"]
    inv = {v: k for k, v in label_map.items()}
    result = []
    for lbl in order:
        idx = inv.get(lbl)
        val = trans_row[idx] if idx is not None and 0 <= idx < len(trans_row) else 0.0
        result.append(float(val) if np.isfinite(val) else 0.0)
    total = sum(result) or 1.0
    return [r / total for r in result]


def _compute_gate_status(model_ic: float):
    if model_ic is None or not np.isfinite(model_ic):
        return GateStatus.degraded
    if model_ic < 0.0:
        return GateStatus.blocked
    elif model_ic < 0.02:
        return GateStatus.degraded
    return GateStatus.active


def _fallback_regime(nifty_returns: pd.Series, model_ic: float) -> RegimeState:
    try:
        r = nifty_returns.dropna() if nifty_returns is not None else pd.Series(dtype=float)
    except Exception:
        r = pd.Series(dtype=float)

    if len(r) < 20:
        state, confidence = "ranging", 0.60
    else:
        try:
            ret_20 = float(r.tail(20).mean() * 252)
            vol_20 = float(r.tail(20).std() * np.sqrt(252))
        except Exception:
            ret_20, vol_20 = 0.0, 0.15
        if not np.isfinite(vol_20):
            vol_20 = 0.15
        if not np.isfinite(ret_20):
            ret_20 = 0.0
        if vol_20 > 0.30:
            state, confidence = "high_vol", 0.70
        elif ret_20 > 0.10:
            state, confidence = "bull", 0.75
        elif ret_20 < -0.05:
            state, confidence = "bear", 0.70
        else:
            state, confidence = "ranging", 0.65

    kelly = KELLY_REGIME_FACTORS.get(state, 0.5)
    gate = _compute_gate_status(model_ic)
    return RegimeState(
        state=RegimeName(state), confidence=confidence, kelly_factor=kelly,
        model_ic=model_ic if model_ic is not None and np.isfinite(model_ic) else 0.05,
        gate_status=gate,
        transition_prob=[0.80, 0.05, 0.05, 0.10] if state == "bull"
                        else [0.05, 0.80, 0.05, 0.10] if state == "bear"
                        else [0.05, 0.10, 0.75, 0.10] if state == "high_vol"
                        else [0.15, 0.10, 0.05, 0.70],
    )


_detector: Optional[RegimeDetector] = None


def get_regime_detector() -> RegimeDetector:
    global _detector
    if _detector is None:
        _detector = RegimeDetector()
    return _detector

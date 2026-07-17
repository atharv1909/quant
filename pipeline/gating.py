"""Mixture-of-Experts Gating — Playbook Sec 2.4 (load-balanced routing) and
Sec 2.5 (RL-controlled gating comparison arm). See original docstring intent
in the Experimentation Playbook. Hardened: every path that touches sklearn
objects or the joblib checkpoint is guarded so a corrupt/incompatible gate
falls back to `static_prior` rather than raising mid-pipeline.
"""
from __future__ import annotations
import logging
from typing import Optional

import numpy as np

from quantis.config import (
    N_EXPERTS, GATE_LOAD_BALANCE_COEF, GATE_HIDDEN_DIM, GATE_EPOCHS, GATE_LR,
    GATE_REGIME_PRIOR, GATE_COLLAPSE_ENTROPY_THRESHOLD, MODELS_DIR,
)

logger = logging.getLogger("quantis.gating")

GATE_PATH = MODELS_DIR / "gating_net.pkl"
REGIME_ORDER = ["bull", "bear", "ranging", "high_vol"]


def _regime_onehot(regime_state: str) -> np.ndarray:
    v = np.zeros(len(REGIME_ORDER))
    if regime_state in REGIME_ORDER:
        v[REGIME_ORDER.index(regime_state)] = 1.0
    return v


def gate_collapse_diagnostics(weight_history: np.ndarray) -> dict:
    try:
        weight_history = np.asarray(weight_history, dtype=np.float64)
    except (ValueError, TypeError):
        weight_history = np.array([])

    if weight_history.size == 0:
        return {
            "per_expert_utilization": [1.0 / N_EXPERTS] * N_EXPERTS,
            "normalised_entropy": 1.0, "collapsed": False,
        }
    mean_w = np.nan_to_num(weight_history, nan=0.0).mean(axis=0)
    total = mean_w.sum()
    mean_w = mean_w / total if total > 1e-12 else np.ones_like(mean_w) / len(mean_w)
    entropy = -np.sum(mean_w * np.log(mean_w + 1e-12))
    max_entropy = np.log(len(mean_w)) if len(mean_w) > 1 else 1.0
    norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 1.0
    norm_entropy = float(np.clip(norm_entropy, 0.0, 1.0))
    return {
        "per_expert_utilization": [round(float(w), 4) for w in mean_w],
        "normalised_entropy": norm_entropy,
        "collapsed": norm_entropy < GATE_COLLAPSE_ENTROPY_THRESHOLD,
    }


def load_balancing_loss(gate_probs: np.ndarray) -> float:
    try:
        importance = np.asarray(gate_probs, dtype=np.float64).sum(axis=0)
        mean = importance.mean()
        if mean < 1e-12:
            return 0.0
        cv = importance.std() / mean
        return float(cv ** 2) if np.isfinite(cv) else 0.0
    except Exception as e:
        logger.debug("load_balancing_loss failed (%s)", e)
        return 0.0


class MoEGate:
    """Regime + per-stock-signal conditioned soft gate over the 5 experts.
    Order: [T-KAN, LightGBM, PatchTST, IL, GNN]
    """

    def __init__(self):
        self.net = None
        self.scaler = None
        self._load()

    def _load(self):
        try:
            import joblib
            if GATE_PATH.exists():
                saved = joblib.load(GATE_PATH)
                self.net = saved.get("net")
                self.scaler = saved.get("scaler")
                if self.net is not None and self.scaler is not None:
                    logger.info("Loaded learned MoE gate from %s", GATE_PATH)
                else:
                    self.net = None
        except Exception as e:
            logger.info("Gate checkpoint load skipped (%s)", e)
            self.net = None

    @staticmethod
    def static_prior(regime_state: str) -> np.ndarray:
        w = np.array(GATE_REGIME_PRIOR.get(regime_state, (0.2, 0.2, 0.2, 0.2, 0.2)), dtype=np.float64)
        total = w.sum()
        return w / total if total > 1e-12 else np.ones(N_EXPERTS) / N_EXPERTS

    def fit(self, regime_labels: list[str], expert_outputs: np.ndarray, targets: np.ndarray):
        try:
            expert_outputs = np.asarray(expert_outputs, dtype=np.float64)
            targets = np.asarray(targets, dtype=np.float64)
            if expert_outputs.ndim != 2 or expert_outputs.shape[0] == 0 or len(regime_labels) != expert_outputs.shape[0]:
                logger.warning("Gate training skipped — malformed inputs (shape=%s, n_labels=%d)",
                              getattr(expert_outputs, "shape", None), len(regime_labels))
                self.net = None
                return

            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import StandardScaler

            regime_feats = np.stack([_regime_onehot(r) for r in regime_labels])
            X = np.concatenate([regime_feats, np.nan_to_num(expert_outputs)], axis=1)

            errors = np.abs(expert_outputs - targets.reshape(-1, 1))
            errors = np.nan_to_num(errors, nan=1e3)
            soft_targets = _softmax_rows(-errors * 20.0)
            hard_labels = soft_targets.argmax(axis=1)
            if len(np.unique(hard_labels)) < 2:
                logger.warning("Gate training skipped — target labels collapsed to a single class")
                self.net = None
                return

            self.scaler = StandardScaler()
            X_s = self.scaler.fit_transform(X)

            self.net = MLPClassifier(
                hidden_layer_sizes=(GATE_HIDDEN_DIM,), max_iter=GATE_EPOCHS,
                learning_rate_init=GATE_LR, random_state=42,
            )
            self.net.fit(X_s, hard_labels)

            probs = self.net.predict_proba(X_s)
            lb_loss = load_balancing_loss(probs)
            logger.info("MoE gate trained — load-balance CV^2=%.4f (lower=better)", lb_loss)

            import joblib
            GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"net": self.net, "scaler": self.scaler}, GATE_PATH)
        except Exception as e:
            logger.warning("Gate training failed (%s) — will use static regime prior", e)
            self.net = None

    def compute_weights(self, regime_state: str, expert_outputs: np.ndarray) -> tuple[np.ndarray, dict]:
        try:
            expert_outputs = np.asarray(expert_outputs, dtype=np.float64)
        except (ValueError, TypeError):
            expert_outputs = np.zeros((0, N_EXPERTS))
        n = expert_outputs.shape[0] if expert_outputs.ndim == 2 else 0

        if n == 0:
            prior = self.static_prior(regime_state)
            diag = gate_collapse_diagnostics(np.tile(prior, (1, 1)))
            return np.zeros((0, N_EXPERTS)), diag

        if self.net is not None and self.scaler is not None:
            try:
                regime_feats = np.tile(_regime_onehot(regime_state), (n, 1))
                X = np.concatenate([regime_feats, np.nan_to_num(expert_outputs)], axis=1)
                X_s = self.scaler.transform(X)
                probs = self.net.predict_proba(X_s)
                if probs.shape[1] < N_EXPERTS:
                    pad = np.tile(self.static_prior(regime_state), (n, 1)) * 1e-3
                    pad[:, :probs.shape[1]] += probs
                    row_sums = pad.sum(axis=1, keepdims=True)
                    row_sums[row_sums < 1e-12] = 1.0
                    probs = pad / row_sums
                diag = gate_collapse_diagnostics(probs)
                return probs, diag
            except Exception as e:
                logger.warning("Learned gate inference failed (%s) — using static prior", e)

        prior = self.static_prior(regime_state)
        probs = np.tile(prior, (n, 1))
        diag = gate_collapse_diagnostics(probs)
        return probs, diag


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    denom = e.sum(axis=1, keepdims=True)
    denom[denom < 1e-12] = 1.0
    return e / denom


class RLGateController:
    """Sec 2.5: RL-controlled gate — comparison arm, not primary."""

    def __init__(self, n_experts: int = N_EXPERTS, lr: float = 0.05):
        self.n_experts = n_experts
        self.lr = lr
        self.theta = np.zeros((len(REGIME_ORDER), n_experts))

    def _policy(self, regime_state: str) -> np.ndarray:
        idx = REGIME_ORDER.index(regime_state) if regime_state in REGIME_ORDER else 0
        logits = self.theta[idx]
        logits = np.nan_to_num(logits)
        probs = np.exp(logits - logits.max())
        total = probs.sum()
        return probs / total if total > 1e-12 else np.ones(self.n_experts) / self.n_experts

    def act(self, regime_state: str, top_k: int = 2) -> np.ndarray:
        probs = self._policy(regime_state)
        top_k = min(max(top_k, 1), self.n_experts)
        top_idx = np.argsort(probs)[::-1][:top_k]
        w = np.zeros(self.n_experts)
        subset_sum = probs[top_idx].sum()
        w[top_idx] = probs[top_idx] / subset_sum if subset_sum > 1e-12 else 1.0 / top_k
        return w

    def update(self, regime_state: str, chosen_weights: np.ndarray, reward: float):
        if not np.isfinite(reward):
            logger.debug("RLGateController.update: non-finite reward, skipping update")
            return
        idx = REGIME_ORDER.index(regime_state) if regime_state in REGIME_ORDER else 0
        probs = self._policy(regime_state)
        grad = np.nan_to_num(chosen_weights) - probs
        self.theta[idx] += self.lr * reward * grad

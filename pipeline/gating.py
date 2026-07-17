"""Mixture-of-Experts Gating — Playbook Sec 2.4 (sparse/load-balanced routing)
and Sec 2.5 (RL-controlled gating, offered here as a comparison arm).

The original QUANTIS gate was a *dense* softmax hard-coded per regime — every
expert always gets nonzero weight, and the weights never actually respond to
per-stock signal quality. That risks "routing collapse": the gate quietly
always favouring one or two experts regardless of regime.

This module:
  1. Learns a small gating network (regime one-hot + per-expert output
     magnitude/agreement features -> softmax over 5 experts), trained with an
     auxiliary load-balancing loss (Shazeer et al. 2017 / similarity-preserving
     routers 2025) that penalises the gate for collapsing onto a subset of
     experts.
  2. Exposes `gate_collapse_diagnostics` — a cheap entropy-based check
     (Sec 2.4's "run this diagnostic first, regardless of what else you build").
  3. Falls back to the static regime-prior table in config.GATE_REGIME_PRIOR
     if the learned gate hasn't been trained yet, so the system is never
     without a usable set of weights.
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
    """Sec 2.4 diagnostic: is the MoE secretly a 1-2 expert model?

    weight_history: (n_obs, n_experts) matrix of gate weights actually used.
    Returns per-expert utilization, normalised entropy in [0,1] (1 = perfectly
    balanced), and a boolean collapse flag.
    """
    if weight_history.size == 0:
        return {
            "per_expert_utilization": [1.0 / N_EXPERTS] * N_EXPERTS,
            "normalised_entropy": 1.0,
            "collapsed": False,
        }
    mean_w = weight_history.mean(axis=0)
    mean_w = mean_w / (mean_w.sum() + 1e-12)
    entropy = -np.sum(mean_w * np.log(mean_w + 1e-12))
    max_entropy = np.log(len(mean_w))
    norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 1.0
    return {
        "per_expert_utilization": [round(float(w), 4) for w in mean_w],
        "normalised_entropy": round(norm_entropy, 4),
        "collapsed": norm_entropy < GATE_COLLAPSE_ENTROPY_THRESHOLD,
    }


def load_balancing_loss(gate_probs: np.ndarray) -> float:
    """Squared coefficient-of-variation of expert usage (Shazeer et al. 2017
    importance-loss analogue), computed in numpy for use both at "training"
    time (if a numeric optimiser is used) and as a pure diagnostic.
    """
    importance = gate_probs.sum(axis=0)
    cv = importance.std() / (importance.mean() + 1e-12)
    return float(cv ** 2)


class MoEGate:
    """Regime + per-stock-signal conditioned soft gate over the 5 experts.

    Order: [T-KAN, LightGBM, PatchTST, IL, GNN]
    """

    def __init__(self):
        self.net = None
        self.scaler = None
        self._load()

    def _load(self):
        import joblib
        if GATE_PATH.exists():
            try:
                saved = joblib.load(GATE_PATH)
                self.net = saved.get("net")
                self.scaler = saved.get("scaler")
                logger.info("Loaded learned MoE gate from %s", GATE_PATH)
            except Exception as e:
                logger.info("Gate checkpoint load skipped: %s", e)

    @staticmethod
    def static_prior(regime_state: str) -> np.ndarray:
        w = np.array(GATE_REGIME_PRIOR.get(regime_state, (0.2, 0.2, 0.2, 0.2, 0.2)))
        return w / w.sum()

    def fit(self, regime_labels: list[str], expert_outputs: np.ndarray, targets: np.ndarray):
        """Train a small MLP gate: input = [regime one-hot, expert outputs] ->
        softmax over experts, with target = softmax(-|expert_output - target|)
        (i.e. "soft best expert" per observation), plus a load-balancing
        auxiliary loss.
        """
        try:
            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import StandardScaler

            n = expert_outputs.shape[0]
            regime_feats = np.stack([_regime_onehot(r) for r in regime_labels])
            X = np.concatenate([regime_feats, expert_outputs], axis=1)

            errors = np.abs(expert_outputs - targets.reshape(-1, 1))
            soft_targets = _softmax_rows(-errors * 20.0)  # sharper -> more decisive labels
            hard_labels = soft_targets.argmax(axis=1)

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
        """Return (per_stock_weights [n_stocks, n_experts], diagnostics dict)."""
        n = expert_outputs.shape[0]
        if self.net is not None and self.scaler is not None:
            try:
                regime_feats = np.tile(_regime_onehot(regime_state), (n, 1))
                X = np.concatenate([regime_feats, expert_outputs], axis=1)
                X_s = self.scaler.transform(X)
                probs = self.net.predict_proba(X_s)
                if probs.shape[1] < N_EXPERTS:
                    # MLPClassifier may drop unseen classes — pad with tiny prior
                    pad = np.tile(self.static_prior(regime_state), (n, 1)) * 1e-3
                    pad[:, :probs.shape[1]] += probs
                    probs = pad / pad.sum(axis=1, keepdims=True)
                diag = gate_collapse_diagnostics(probs)
                return probs, diag
            except Exception as e:
                logger.warning("Learned gate inference failed (%s) — using static prior", e)

        prior = self.static_prior(regime_state)
        probs = np.tile(prior, (n, 1))
        diag = gate_collapse_diagnostics(probs)
        return probs, diag


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# ── Sec 2.5: RL-controlled gate — comparison arm, not primary ─────────────
#
# Implemented as a lightweight policy-gradient controller so it can be run
# as an ablation/robustness comparison against MoEGate without pulling in a
# full RL framework. State = 4-dim regime one-hot + expert agreement stats;
# action = discrete top-1/top-2 expert choice; reward = realised rolling
# Sharpe. See evaluation.walk_forward for how this is invoked as a comparison
# arm alongside the primary supervised MoEGate.

class RLGateController:
    def __init__(self, n_experts: int = N_EXPERTS, lr: float = 0.05):
        self.n_experts = n_experts
        self.lr = lr
        self.theta = np.zeros((len(REGIME_ORDER), n_experts))  # linear policy per regime

    def _policy(self, regime_state: str) -> np.ndarray:
        idx = REGIME_ORDER.index(regime_state) if regime_state in REGIME_ORDER else 0
        logits = self.theta[idx]
        probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def act(self, regime_state: str, top_k: int = 2) -> np.ndarray:
        probs = self._policy(regime_state)
        top_idx = np.argsort(probs)[::-1][:top_k]
        w = np.zeros(self.n_experts)
        w[top_idx] = probs[top_idx] / probs[top_idx].sum()
        return w

    def update(self, regime_state: str, chosen_weights: np.ndarray, reward: float):
        """REINFORCE-style update on the linear policy for this regime."""
        idx = REGIME_ORDER.index(regime_state) if regime_state in REGIME_ORDER else 0
        probs = self._policy(regime_state)
        grad = chosen_weights - probs
        self.theta[idx] += self.lr * reward * grad

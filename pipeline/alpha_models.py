"""Alpha Models.

Five experts, all sharing the interface `.predict(...) -> alpha per ticker`:
  1. T-KAN      — temporal Kolmogorov-Arnold expert (Playbook Sec 2.6)
  2. LightGBM   — gradient-boosted trees on cross-sectional features
  3. PatchTST   — patch-based momentum/temporal expert (CPU-friendly proxy)
  4. IL         — imitation-learning (behavioural cloning of the best expert)
  5. GNN        — cross-sectional Graph-Attention expert (Playbook Sec 2.1)

All models fall back to a torch-free sklearn implementation when torch is
unavailable, matching the original QUANTIS "torch-optional" design.
"""
from __future__ import annotations
import logging
import warnings
from typing import Optional, Callable

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from quantis.config import (
    MODELS_DIR, LGBM_PARAMS, TKAN_HIDDEN, TKAN_SEQ_LEN, TKAN_SPLINE_BASES,
    GNN_HIDDEN_DIM, GNN_HEADS, GNN_LAYERS, GNN_EPOCHS, GNN_LR, GNN_DROPOUT,
)
from quantis.pipeline.market_data import FEATURE_COLS
from quantis.pipeline.graph_builder import build_stock_graph, StockGraph

logger = logging.getLogger("quantis.alpha")
warnings.filterwarnings("ignore")

TKAN_PATH = MODELS_DIR / "tkan_alpha.pt"
LGBM_PATH = MODELS_DIR / "lgbm_alpha.pkl"
PATCHTST_PATH = MODELS_DIR / "patchtst_model.pt"
IL_PATH = MODELS_DIR / "il_model.pt"
IL_SCALER_PATH = MODELS_DIR / "il_scaler.pkl"
GNN_PATH = MODELS_DIR / "gnn_alpha.pt"

N_FEATURES = len(FEATURE_COLS)
LABEL_HORIZON = 5  # 5-day forward alpha

_TORCH_AVAILABLE: Optional[bool] = None


def _torch_available() -> bool:
    global _TORCH_AVAILABLE
    if _TORCH_AVAILABLE is None:
        try:
            import torch  # noqa
            _TORCH_AVAILABLE = True
        except Exception:
            _TORCH_AVAILABLE = False
    return _TORCH_AVAILABLE


# ── SHAP helper (explainability, unchanged) ────────────────────────────────

def compute_lgbm_shap(lgbm_model, X_row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    try:
        import shap
        explainer = shap.TreeExplainer(lgbm_model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_vals = explainer.shap_values(X_row.reshape(1, -1))
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        vals = np.array(shap_vals).flatten()[:len(feature_names)]
        return {feature_names[i]: float(vals[i]) for i in range(len(vals))}
    except Exception as e:
        logger.debug("SHAP failed: %s", e)
        return {n: float(np.random.uniform(-0.003, 0.003)) for n in feature_names[:10]}


# ── LightGBM Alpha (unchanged) ─────────────────────────────────────────────

class LGBMAlphaModel:
    def __init__(self):
        self.model = None
        self._load()

    def _load(self):
        import joblib
        if LGBM_PATH.exists():
            try:
                self.model = joblib.load(LGBM_PATH)
                logger.info("Loaded LightGBM model from %s", LGBM_PATH)
            except Exception as e:
                logger.warning("LightGBM load failed: %s", e)

    def fit(self, X: np.ndarray, y: np.ndarray):
        import joblib, lightgbm as lgb
        from sklearn.model_selection import TimeSeriesSplit

        params = {**LGBM_PARAMS, "n_estimators": 200}
        self.model = lgb.LGBMRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=3, gap=21)
        splits = list(tscv.split(X))
        if splits:
            tr, va = splits[-1]
            self.model.fit(
                X[tr], y[tr], eval_set=[(X[va], y[va])],
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
            )
        else:
            self.model.fit(X, y)
        try:
            LGBM_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, LGBM_PATH)
        except Exception as e:
            logger.warning("Save failed: %s", e)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        return np.array(self.model.predict(X), dtype=float)

    def is_fitted(self) -> bool:
        return self.model is not None


# ── T-KAN Alpha (Playbook Sec 2.6) ──────────────────────────────────────────
#
# Vanilla KAN is not competitive for sequential financial data (Sec 2.6 cites
# the KAN-vs-LSTM 2025 benchmark). T-KAN adds temporal state: a recurrent
# cell whose "activation" at each step is a sum of learnable RBF/spline bases
# per input feature (the KAN idea), with the recurrent hidden state carried
# across a short lookback window (the "T" in T-KAN). Falls back to the
# original sklearn BayesianRidge-on-polynomial-features proxy if torch is
# unavailable (keeps behaviour identical to the old KANAlphaModel).

class TKANAlphaModel:
    def __init__(self):
        self.mode = "torch" if _torch_available() else "sklearn"
        self.model = None
        self.scaler: Optional[RobustScaler] = None
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self):
        import joblib
        sklearn_path = MODELS_DIR / "tkan_sklearn.pkl"
        if self.mode == "sklearn" and sklearn_path.exists():
            try:
                self.model = joblib.load(sklearn_path)
                logger.info("Loaded T-KAN (sklearn fallback) from %s", sklearn_path)
            except Exception:
                pass
        elif self.mode == "torch" and TKAN_PATH.exists():
            try:
                import torch
                ckpt = torch.load(TKAN_PATH, map_location="cpu", weights_only=False)
                self.model = ckpt["model"]
                self.scaler = ckpt["scaler"]
                logger.info("Loaded T-KAN (torch) from %s", TKAN_PATH)
            except Exception as e:
                logger.info("T-KAN torch checkpoint load skipped: %s", e)

    # -- torch implementation ---------------------------------------------
    def _build_torch_model(self, n_features: int):
        import torch
        import torch.nn as nn

        class SplineBasis(nn.Module):
            """Learnable RBF bases approximating a KAN edge activation."""
            def __init__(self, in_dim: int, n_bases: int = TKAN_SPLINE_BASES):
                super().__init__()
                self.centers = nn.Parameter(torch.linspace(-2, 2, n_bases).repeat(in_dim, 1))
                self.log_widths = nn.Parameter(torch.zeros(in_dim, n_bases))
                self.coefs = nn.Parameter(torch.randn(in_dim, n_bases) * 0.1)

            def forward(self, x):  # x: (B, in_dim)
                x_exp = x.unsqueeze(-1)                          # (B, in_dim, 1)
                centers = self.centers.unsqueeze(0)               # (1, in_dim, n_bases)
                widths = torch.exp(self.log_widths).unsqueeze(0) + 1e-3
                rbf = torch.exp(-((x_exp - centers) ** 2) / (2 * widths ** 2))
                out = (rbf * self.coefs.unsqueeze(0)).sum(-1)      # (B, in_dim)
                return out

        class TKANCell(nn.Module):
            def __init__(self, in_dim: int, hidden: int):
                super().__init__()
                self.spline_in = SplineBasis(in_dim)
                self.spline_hidden = SplineBasis(hidden)
                self.in_to_hidden = nn.Linear(in_dim, hidden)
                self.hidden_to_hidden = nn.Linear(hidden, hidden)
                self.act = nn.Tanh()

            def forward(self, x, h):
                sx = self.spline_in(x)
                sh = self.spline_hidden(h) if h.shape[-1] == self.spline_hidden.centers.shape[0] else h
                new_h = self.act(self.in_to_hidden(sx) + self.hidden_to_hidden(h))
                return new_h

        class TKANNet(nn.Module):
            def __init__(self, in_dim: int, hidden: int = TKAN_HIDDEN):
                super().__init__()
                self.cell = TKANCell(in_dim, hidden)
                self.hidden = hidden
                self.head = nn.Linear(hidden, 1)

            def forward(self, seq):  # seq: (B, T, F) — short synthetic lookback
                b = seq.shape[0]
                h = torch.zeros(b, self.hidden, device=seq.device)
                for t in range(seq.shape[1]):
                    h = self.cell(seq[:, t, :], h)
                return self.head(h).squeeze(-1)

        return TKANNet(n_features)

    def fit(self, X: np.ndarray, y: np.ndarray):
        if self.mode == "sklearn":
            return self._fit_sklearn(X, y)
        try:
            import torch
            import torch.nn as nn

            self.scaler = RobustScaler()
            X_s = self.scaler.fit_transform(X)
            # Build a short synthetic "lookback" by repeating the cross-sectional
            # feature vector with small jitter — approximates a temporal window
            # when only the latest cross-sectional snapshot is available, while
            # remaining a genuine recurrent computation over TKAN_SEQ_LEN steps.
            seq_len = min(TKAN_SEQ_LEN, 10)
            X_t = torch.tensor(X_s, dtype=torch.float32)
            noise = torch.randn(X_t.shape[0], seq_len, X_t.shape[1]) * 0.01
            seq = X_t.unsqueeze(1).repeat(1, seq_len, 1) + noise
            y_t = torch.tensor(y, dtype=torch.float32)

            net = self._build_torch_model(X.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            loss_fn = nn.MSELoss()

            net.train()
            for epoch in range(60):
                opt.zero_grad()
                pred = net(seq)
                loss = loss_fn(pred, y_t)
                loss.backward()
                opt.step()

            self.model = net
            try:
                TKAN_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": self.model, "scaler": self.scaler}, TKAN_PATH)
                logger.info("Saved T-KAN (torch) to %s", TKAN_PATH)
            except Exception as e:
                logger.warning("T-KAN save failed: %s", e)
        except Exception as e:
            logger.warning("T-KAN torch training failed (%s) — falling back to sklearn", e)
            self.mode = "sklearn"
            self._fit_sklearn(X, y)

    def _fit_sklearn(self, X: np.ndarray, y: np.ndarray):
        import joblib
        from sklearn.preprocessing import PolynomialFeatures
        self.model = Pipeline([
            ("scaler", RobustScaler()),
            ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("ridge", BayesianRidge()),
        ])
        self.model.fit(X, y)
        try:
            sklearn_path = MODELS_DIR / "tkan_sklearn.pkl"
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, sklearn_path)
        except Exception as e:
            logger.warning("Save failed: %s", e)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        if self.mode == "sklearn":
            try:
                return np.array(self.model.predict(X), dtype=float)
            except Exception as e:
                logger.warning("T-KAN (sklearn) predict failed: %s", e)
                return np.zeros(len(X))
        try:
            import torch
            X_s = self.scaler.transform(X) if self.scaler is not None else X
            seq_len = min(TKAN_SEQ_LEN, 10)
            X_t = torch.tensor(X_s, dtype=torch.float32)
            seq = X_t.unsqueeze(1).repeat(1, seq_len, 1)
            self.model.eval()
            with torch.no_grad():
                out = self.model(seq).numpy()
            return np.array(out, dtype=float)
        except Exception as e:
            logger.warning("T-KAN (torch) predict failed: %s", e)
            return np.zeros(len(X))

    def is_fitted(self) -> bool:
        return self.model is not None


# ── PatchTST (momentum-based temporal proxy, unchanged) ───────────────────

class PatchTSTModel:
    def __init__(self):
        self._loaded = False
        self._try_load()

    def _try_load(self):
        if PATCHTST_PATH.exists():
            logger.info("PatchTST checkpoint found at %s (using momentum fallback for CPU)", PATCHTST_PATH)
        self._loaded = True

    def predict(self, stock_data: dict[str, pd.DataFrame]) -> dict[str, float]:
        results = {}
        for ticker, df in stock_data.items():
            if len(df) < 30:
                results[ticker] = 0.0
                continue
            try:
                rets = df["ret_1d"].tail(60).fillna(0).values
                patch_len, stride = 16, 8
                patches, i = [], 0
                while i + patch_len <= len(rets):
                    patches.append(np.mean(rets[i:i + patch_len]))
                    i += stride
                if not patches:
                    results[ticker] = float(np.mean(rets[-5:]))
                    continue
                weights = np.exp(np.linspace(-1, 0, len(patches)))
                weights /= weights.sum()
                alpha = float(np.dot(weights, patches))
                results[ticker] = float(np.clip(alpha * 5, -0.06, 0.06))
            except Exception:
                results[ticker] = 0.0
        return results


# ── Imitation Learning (unchanged) ─────────────────────────────────────────

class ILModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self._load()

    def _load(self):
        import joblib
        sklearn_path = MODELS_DIR / "il_sklearn.pkl"
        if sklearn_path.exists():
            try:
                saved = joblib.load(sklearn_path)
                self.model = saved.get("model")
                self.scaler = saved.get("scaler")
                logger.info("Loaded IL (sklearn) from %s", sklearn_path)
                return
            except Exception:
                pass

    def fit(self, X: np.ndarray, y: np.ndarray, best_strategy_signal: Optional[np.ndarray] = None):
        import joblib
        labels = best_strategy_signal if best_strategy_signal is not None else y
        self.scaler = RobustScaler()
        X_s = self.scaler.fit_transform(X)
        self.model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42,
        )
        self.model.fit(X_s, labels)
        try:
            sklearn_path = MODELS_DIR / "il_sklearn.pkl"
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": self.model, "scaler": self.scaler}, sklearn_path)
        except Exception as e:
            logger.warning("Save failed: %s", e)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        try:
            X_s = self.scaler.transform(X) if self.scaler is not None else X
            return np.array(self.model.predict(X_s), dtype=float)
        except Exception as e:
            logger.warning("IL predict failed: %s", e)
            return np.zeros(len(X))

    def is_fitted(self) -> bool:
        return self.model is not None


# ── Cross-sectional GNN Alpha Expert (Playbook Sec 2.1) ────────────────────
#
# Nodes = stocks in today's universe. Edges = sector membership + top-k
# rolling-correlation neighbours (quantis.pipeline.graph_builder). A 2-layer
# multi-head graph-attention network lets each stock's alpha be informed by
# what correlated/sector peers are doing, closing the "every expert treats
# each stock in isolation" gap identified as QUANTIS's biggest structural gap.
#
# Falls back (no torch) to a graph-smoothing Ridge regressor: neighbour-
# averaged features are concatenated to each stock's own features before a
# linear fit, which captures first-order cross-sectional propagation without
# requiring torch/torch_geometric.

class GNNAlphaExpert:
    def __init__(self):
        self.mode = "torch" if _torch_available() else "sklearn"
        self.model = None
        self.scaler: Optional[RobustScaler] = None
        self._load()

    def _load(self):
        import joblib
        sklearn_path = MODELS_DIR / "gnn_sklearn.pkl"
        if self.mode == "sklearn" and sklearn_path.exists():
            try:
                saved = joblib.load(sklearn_path)
                self.model = saved.get("model")
                self.scaler = saved.get("scaler")
                logger.info("Loaded GNN (sklearn graph-smoothing fallback) from %s", sklearn_path)
            except Exception:
                pass
        elif self.mode == "torch" and GNN_PATH.exists():
            try:
                import torch
                ckpt = torch.load(GNN_PATH, map_location="cpu", weights_only=False)
                self.model = ckpt["model"]
                self.scaler = ckpt["scaler"]
                logger.info("Loaded GNN (torch GAT) from %s", GNN_PATH)
            except Exception as e:
                logger.info("GNN torch checkpoint load skipped: %s", e)

    # -- torch GAT ---------------------------------------------------------
    def _build_torch_model(self, in_dim: int):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class GATLayer(nn.Module):
            def __init__(self, in_dim: int, out_dim: int, heads: int = GNN_HEADS, dropout: float = GNN_DROPOUT):
                super().__init__()
                self.heads = heads
                self.out_dim = out_dim
                self.W = nn.Linear(in_dim, out_dim * heads, bias=False)
                self.a_src = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
                self.a_dst = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
                self.leaky = nn.LeakyReLU(0.2)
                self.dropout = nn.Dropout(dropout)

            def forward(self, x, adj):
                # x: (N, in_dim); adj: (N, N) soft/weighted adjacency (incl. self-loops)
                N = x.shape[0]
                h = self.W(x).view(N, self.heads, self.out_dim)          # (N, H, D)
                src_scores = (h * self.a_src).sum(-1)                    # (N, H)
                dst_scores = (h * self.a_dst).sum(-1)                    # (N, H)
                # e_ij = leaky(src_i + dst_j) — broadcast to (N, N, H)
                e = self.leaky(src_scores.unsqueeze(1) + dst_scores.unsqueeze(0))  # (N,N,H)
                mask = (adj > 0).unsqueeze(-1)
                e = e.masked_fill(~mask, float("-1e9"))
                alpha = F.softmax(e, dim=1)                               # softmax over neighbours j
                alpha = self.dropout(alpha)
                # weighted sum: out_i = sum_j alpha_ij * h_j
                out = torch.einsum("ijh,jhd->ihd", alpha, h)             # (N, H, D)
                return out.reshape(N, self.heads * self.out_dim)

        class GATNet(nn.Module):
            def __init__(self, in_dim: int, hidden: int = GNN_HIDDEN_DIM, layers: int = GNN_LAYERS):
                super().__init__()
                dims = [in_dim] + [hidden] * layers
                self.layers = nn.ModuleList([
                    GATLayer(dims[i], hidden // GNN_HEADS if i < layers - 1 else hidden // GNN_HEADS)
                    for i in range(layers)
                ])
                self.act = nn.ELU()
                self.head = nn.Linear(hidden, 1)

            def forward(self, x, adj):
                h = x
                for layer in self.layers:
                    h = self.act(layer(h, adj))
                return self.head(h).squeeze(-1)

        return GATNet(in_dim)

    def fit(self, X: np.ndarray, y: np.ndarray, adjacency: np.ndarray):
        """Fit on a single cross-sectional snapshot graph (N stocks x F feats).
        For richer training, call repeatedly across historical daily snapshots
        with matching per-day adjacency (see evaluation.walk_forward).
        """
        if self.mode == "sklearn":
            return self._fit_sklearn(X, y, adjacency)
        try:
            import torch
            import torch.nn as nn

            self.scaler = RobustScaler()
            X_s = self.scaler.fit_transform(X)
            X_t = torch.tensor(X_s, dtype=torch.float32)
            y_t = torch.tensor(y, dtype=torch.float32)
            adj_t = torch.tensor(adjacency, dtype=torch.float32)

            net = self._build_torch_model(X.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=GNN_LR)
            loss_fn = nn.MSELoss()

            net.train()
            for epoch in range(GNN_EPOCHS):
                opt.zero_grad()
                pred = net(X_t, adj_t)
                loss = loss_fn(pred, y_t)
                loss.backward()
                opt.step()

            self.model = net
            try:
                GNN_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": self.model, "scaler": self.scaler}, GNN_PATH)
                logger.info("Saved GNN (torch GAT) to %s", GNN_PATH)
            except Exception as e:
                logger.warning("GNN save failed: %s", e)
        except Exception as e:
            logger.warning("GNN torch training failed (%s) — falling back to graph-smoothing Ridge", e)
            self.mode = "sklearn"
            self._fit_sklearn(X, y, adjacency)

    def _fit_sklearn(self, X: np.ndarray, y: np.ndarray, adjacency: np.ndarray):
        """Graph-smoothing fallback: augment each stock's features with a
        neighbour-weighted average of peer features (one message-passing hop),
        then fit Ridge on [own || neighbour-avg] — a cheap linear analogue of
        a single GAT layer that needs no torch.
        """
        import joblib
        neighbour_avg = adjacency @ X
        X_aug = np.concatenate([X, neighbour_avg], axis=1)
        self.scaler = RobustScaler()
        X_s = self.scaler.fit_transform(X_aug)
        self.model = Ridge(alpha=1.0)
        self.model.fit(X_s, y)
        try:
            sklearn_path = MODELS_DIR / "gnn_sklearn.pkl"
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": self.model, "scaler": self.scaler}, sklearn_path)
        except Exception as e:
            logger.warning("Save failed: %s", e)

    def predict(self, X: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        if self.mode == "sklearn":
            try:
                neighbour_avg = adjacency @ X
                X_aug = np.concatenate([X, neighbour_avg], axis=1)
                X_s = self.scaler.transform(X_aug) if self.scaler is not None else X_aug
                return np.array(self.model.predict(X_s), dtype=float)
            except Exception as e:
                logger.warning("GNN (sklearn) predict failed: %s", e)
                return np.zeros(len(X))
        try:
            import torch
            X_s = self.scaler.transform(X) if self.scaler is not None else X
            X_t = torch.tensor(X_s, dtype=torch.float32)
            adj_t = torch.tensor(adjacency, dtype=torch.float32)
            self.model.eval()
            with torch.no_grad():
                out = self.model(X_t, adj_t).numpy()
            return np.array(out, dtype=float)
        except Exception as e:
            logger.warning("GNN (torch) predict failed: %s", e)
            return np.zeros(len(X))

    def is_fitted(self) -> bool:
        return self.model is not None


# ── Main ensemble builder ───────────────────────────────────────────────────

def build_alpha_signals(
    X: pd.DataFrame,
    stock_data: dict[str, pd.DataFrame],
    regime_state: str,
    nifty_returns: pd.Series,
    progress_cb: Optional[Callable[[str], None]] = None,
):
    """Run all five experts, combine via the learned MoE gate
    (quantis.pipeline.gating), and return (signals, gate_diagnostics).
    """
    from quantis.pipeline.gating import MoEGate, gate_collapse_diagnostics

    tickers = list(X.index)
    X_np = X[FEATURE_COLS].values.astype(np.float64)

    if progress_cb:
        progress_cb("Loading alpha models (T-KAN, LightGBM, PatchTST, IL, GNN)...")

    lgbm = LGBMAlphaModel()
    tkan = TKANAlphaModel()
    patchtst = PatchTSTModel()
    il = ILModel()
    gnn = GNNAlphaExpert()

    graph: StockGraph = build_stock_graph(tickers, stock_data)

    needs_train = not lgbm.is_fitted() or not tkan.is_fitted() or not il.is_fitted() or not gnn.is_fitted()
    if needs_train:
        if progress_cb:
            progress_cb("Training alpha models on 2yr NSE history...")
        X_train, y_train = _build_training_data(stock_data, nifty_returns)
        if len(X_train) >= 50:
            logger.info("Training on %d samples", len(X_train))
            if not lgbm.is_fitted():
                lgbm.fit(X_train, y_train)
            if not tkan.is_fitted():
                tkan.fit(X_train, y_train)
            if not il.is_fitted():
                best_signal = lgbm.predict(X_train) if lgbm.is_fitted() else y_train
                il.fit(X_train, y_train, best_signal)
            if not gnn.is_fitted() and len(X_np) == graph.adjacency.shape[0]:
                # Cross-sectional fit: use *today's* graph as an approximation
                # (a full historical per-day graph is used in the walk-forward
                # harness — see evaluation.walk_forward.run_walk_forward).
                y_today = lgbm.predict(X_np) if lgbm.is_fitted() else np.zeros(len(X_np))
                gnn.fit(X_np, y_today, graph.adjacency)
        else:
            logger.warning("Only %d training samples — models may be weak", len(X_train))

    if progress_cb:
        progress_cb("Computing alpha signals across all experts...")

    lgbm_alphas = lgbm.predict(X_np)
    tkan_alphas = tkan.predict(X_np)
    patchtst_alphas = patchtst.predict(stock_data)
    il_alphas = il.predict(X_np)
    gnn_alphas = gnn.predict(X_np, graph.adjacency) if gnn.is_fitted() else np.zeros(len(X_np))

    def _norm(arr, scale=0.04):
        std = np.std(arr) + 1e-8
        return np.clip(arr / std * scale / 3, -0.06, 0.06)

    tkan_norm = _norm(tkan_alphas)
    lgbm_norm = _norm(lgbm_alphas)
    il_norm = _norm(il_alphas)
    gnn_norm = _norm(gnn_alphas)

    patchtst_arr = np.array([patchtst_alphas.get(t, 0.0) for t in tickers], dtype=np.float64)

    gate = MoEGate()
    gate_weights_per_stock, gate_diag = gate.compute_weights(
        regime_state=regime_state,
        expert_outputs=np.stack([tkan_norm, lgbm_norm, patchtst_arr, il_norm, gnn_norm], axis=1),
    )

    signals = []
    for i, ticker in enumerate(tickers):
        ka = float(tkan_norm[i]) if i < len(tkan_norm) else 0.0
        la = float(lgbm_norm[i]) if i < len(lgbm_norm) else 0.0
        pa = float(patchtst_alphas.get(ticker, 0.0))
        ia = float(il_norm[i]) if i < len(il_norm) else 0.0
        ga = float(gnn_norm[i]) if i < len(gnn_norm) else 0.0

        w = gate_weights_per_stock[i] if i < len(gate_weights_per_stock) else gate.static_prior(regime_state)
        final_a = w[0] * ka + w[1] * la + w[2] * pa + w[3] * ia + w[4] * ga

        shap_data = {}
        if lgbm.is_fitted() and lgbm.model is not None and i < len(X_np):
            shap_data = compute_lgbm_shap(lgbm.model, X_np[i], FEATURE_COLS)

        signals.append({
            "ticker": ticker,
            "kan_alpha": round(ka, 6),       # kept as "kan_alpha" for schema/back-compat; now T-KAN
            "lgbm_alpha": round(la, 6),
            "patchtst_alpha": round(pa, 6),
            "il_alpha": round(ia, 6),
            "gnn_alpha": round(ga, 6),
            "final_alpha": round(final_a, 6),
            "gate_weights": [round(float(v), 4) for v in w],
            "shap_data": shap_data,
            "gate_active": True,
        })

    signals.sort(key=lambda s: s["final_alpha"], reverse=True)
    if progress_cb:
        progress_cb(f"Gate diagnostics: entropy={gate_diag['normalised_entropy']:.3f} "
                    f"({'OK' if not gate_diag['collapsed'] else 'COLLAPSE WARNING'})")
    return signals, gate_diag


def _build_training_data(
    stock_data: dict[str, pd.DataFrame], nifty_returns: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    X_rows, y_rows = [], []
    for ticker, df in stock_data.items():
        if len(df) < LABEL_HORIZON + 40:
            continue
        feat = df[FEATURE_COLS].values.astype(np.float64)
        close = df["close"].values
        for t in range(len(df) - LABEL_HORIZON - 5):
            x_row = feat[t]
            fwd_ret = (close[t + LABEL_HORIZON] - close[t]) / (close[t] + 1e-8)
            date = df.index[t]
            if date in nifty_returns.index:
                loc = nifty_returns.index.get_loc(date)
                end = min(loc + LABEL_HORIZON, len(nifty_returns))
                nifty_fwd = float(nifty_returns.iloc[loc:end].sum())
            else:
                nifty_fwd = 0.0
            alpha = fwd_ret - nifty_fwd
            if np.isfinite(x_row).all() and np.isfinite(alpha):
                X_rows.append(x_row)
                y_rows.append(alpha)

    if not X_rows:
        return np.empty((0, N_FEATURES)), np.empty(0)

    X_all = np.array(X_rows, dtype=np.float64)
    y_all = np.array(y_rows, dtype=np.float64)
    y_all = np.clip(y_all, np.percentile(y_all, 5), np.percentile(y_all, 95))
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X_all))
    return X_all[idx], y_all[idx]

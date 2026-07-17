"""Central configuration for QUANTIS backend."""
from __future__ import annotations
import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "saved_models"
CACHE_DIR = ROOT_DIR / ".cache"

for _d in (DATA_DIR, MODELS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379")
DATABASE_URL: str = os.environ.get("DATABASE_URL", f"sqlite:///{ROOT_DIR}/quantis.db")

RISK_FREE_RATE_ANNUAL: float = 0.071
RISK_FREE_RATE_DAILY: float = RISK_FREE_RATE_ANNUAL / 252
TRADING_DAYS_YEAR: int = 252
NSE_SUFFIX: str = ".NS"

NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "TITAN.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS", "WIPRO.NS", "NTPC.NS",
    "ONGC.NS", "POWERGRID.NS", "HCLTECH.NS", "BAJAJFINSV.NS",
    "COALINDIA.NS", "TATAMOTORS.NS", "ADANIENT.NS", "JSWSTEEL.NS",
    "TATASTEEL.NS", "TECHM.NS", "NESTLEIND.NS", "CIPLA.NS",
    "APOLLOHOSP.NS", "DRREDDY.NS", "BRITANNIA.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "GRASIM.NS", "HINDALCO.NS", "BPCL.NS",
]

NIFTY_NEXT50_TICKERS = [
    # Used for the Sec 4.5 cross-sectional generalisation check
    "ADANIPOWER.NS", "AMBUJACEM.NS", "BANKBARODA.NS", "CANBK.NS", "CHOLAFIN.NS",
    "DLF.NS", "GODREJCP.NS", "HAVELLS.NS", "ICICIGI.NS", "ICICIPRULI.NS",
    "INDIGO.NS", "IOC.NS", "IRFC.NS", "JINDALSTEL.NS", "LICI.NS",
    "LODHA.NS", "LTIM.NS", "MOTHERSON.NS", "PIDILITIND.NS", "PFC.NS",
    "RECLTD.NS", "SIEMENS.NS", "TATAPOWER.NS", "TORNTPHARM.NS", "VBL.NS",
    "VEDL.NS", "ZOMATO.NS", "ZYDUSLIFE.NS",
]

NIFTY50_INDEX = "^NSEI"
INDIA_VIX = "^INDIAVIX"

SECTOR_MAP: dict[str, str] = {
    "RELIANCE.NS": "Energy", "ONGC.NS": "Energy", "BPCL.NS": "Energy",
    "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT", "TECHM.NS": "IT",
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "AXISBANK.NS": "Banking",
    "BAJFINANCE.NS": "NBFC", "BAJAJFINSV.NS": "NBFC",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "NESTLEIND.NS": "FMCG",
    "BRITANNIA.NS": "FMCG",
    "SUNPHARMA.NS": "Pharma", "CIPLA.NS": "Pharma",
    "DRREDDY.NS": "Pharma", "APOLLOHOSP.NS": "Healthcare",
    "LT.NS": "Infra", "POWERGRID.NS": "Utilities",
    "NTPC.NS": "Utilities", "COALINDIA.NS": "Metals",
    "TATASTEEL.NS": "Metals", "JSWSTEEL.NS": "Metals", "HINDALCO.NS": "Metals",
    "MARUTI.NS": "Auto", "TATAMOTORS.NS": "Auto",
    "BAJAJ-AUTO.NS": "Auto", "HEROMOTOCO.NS": "Auto", "EICHERMOT.NS": "Auto",
    "ASIANPAINT.NS": "Paints", "TITAN.NS": "Consumer",
    "ULTRACEMCO.NS": "Cement", "GRASIM.NS": "Cement",
    "BHARTIARTL.NS": "Telecom", "ADANIENT.NS": "Conglomerate",
}

MAX_SINGLE_STOCK_WEIGHT: float = 0.20
MAX_SECTOR_WEIGHT: float = 0.35
MC_N_PATHS: int = 10_000
VAR_CONFIDENCE: float = 0.95

KELLY_REGIME_FACTORS = {
    "bull": 1.0, "ranging": 0.5, "bear": 0.25, "high_vol": 0.0,
}

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 6,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "objective": "regression",
    "metric": "rmse",
    "n_jobs": -1,
    "verbose": -1,
}

HMM_N_COMPONENTS: int = 4
HMM_N_ITER: int = 100
HMM_N_INIT: int = 10
HMM_COVARIANCE_TYPE: str = "diag"

# ── KAN / T-KAN (Sec 2.6) ───────────────────────────────────────────────────
KAN_WIDTH = [84, 64, 32, 1]
KAN_GRID_SIZE: int = 5
KAN_SPLINE_ORDER: int = 3
KAN_EPOCHS: int = 50
KAN_LR: float = 1e-3
KAN_EARLY_STOP: int = 10
TKAN_HIDDEN: int = 32
TKAN_SEQ_LEN: int = 20        # lookback window fed to the recurrent KAN cell
TKAN_SPLINE_BASES: int = 8    # number of learnable RBF/spline bases per feature

# ── Cross-sectional GNN expert (Sec 2.1) ────────────────────────────────────
GNN_HIDDEN_DIM: int = 32
GNN_HEADS: int = 4
GNN_LAYERS: int = 2
GNN_TOPK_CORR_NEIGHBORS: int = 12      # k nearest neighbours by rolling correlation
GNN_CORR_WINDOW: int = 60              # rolling correlation window (days)
GNN_EPOCHS: int = 100
GNN_LR: float = 5e-3
GNN_DROPOUT: float = 0.2

# ── MoE Gating (Sec 2.4 / 2.5) ──────────────────────────────────────────────
N_EXPERTS: int = 5   # KAN/T-KAN, LightGBM, PatchTST, IL, GNN
GATE_LOAD_BALANCE_COEF: float = 0.05    # auxiliary load-balancing loss weight
GATE_HIDDEN_DIM: int = 16
GATE_EPOCHS: int = 200
GATE_LR: float = 1e-2
GATE_COLLAPSE_ENTROPY_THRESHOLD: float = 0.6   # below this (normalised) -> collapse warning

# Static regime->expert prior used as a fallback / initial gate bias.
# Order: [KAN(T-KAN), LGBM, PatchTST, IL, GNN]
GATE_REGIME_PRIOR = {
    "bull":     (0.16, 0.32, 0.20, 0.12, 0.20),
    "bear":     (0.12, 0.28, 0.24, 0.16, 0.20),
    "ranging":  (0.16, 0.20, 0.20, 0.24, 0.20),
    "high_vol": (0.08, 0.24, 0.28, 0.20, 0.20),
}

# ── Conformal, regime-coupled efficacy gate (Sec 2.2) ───────────────────────
CONFORMAL_TARGET_COVERAGE: float = 0.90
CONFORMAL_MIN_CALIBRATION_SAMPLES: int = 30
CONFORMAL_ROLLING_WINDOW: int = 20
CONFORMAL_RECOVERY_STREAK: int = 3
CONFORMAL_BLOCK_STREAK: int = 5

# Legacy heuristic IC gate thresholds — retained only as the "old" baseline
# that Section 2.2 explicitly replaces/compares against.
IC_DEGRADED_THRESHOLD: float = 0.02
IC_BLOCKED_THRESHOLD: float = 0.00
IC_ROLLING_WINDOW: int = 20
IC_RECOVERY_THRESHOLD: float = 0.05

# ── Walk-forward harness (Sec 4 / Phase 0) ──────────────────────────────────
WF_TRAIN_DAYS: int = 252
WF_TEST_DAYS: int = 63
WF_STEP_DAYS: int = 21
WF_EMBARGO_DAYS: int = 21

# Disjoint evaluation windows required by Sec 4.5 (non-optional regime slicing)
EVAL_WINDOWS = {
    "pre_covid":        ("2018-01-01", "2019-12-31"),
    "covid_crash":      ("2020-01-01", "2020-12-31"),
    "post_covid_rerate": ("2021-01-01", "2021-12-31"),
    "tightening_22_24": ("2022-01-01", "2024-12-31"),
}

# ── Statistical rigor (Sec 4.3) ─────────────────────────────────────────────
DSR_NUM_TRIALS_DEFAULT: int = 1     # override with actual # of configs tried
PBO_N_PARTITIONS: int = 16          # CSCV partitions (must be even)
BH_FDR_ALPHA: float = 0.10          # Benjamini-Hochberg FDR control level

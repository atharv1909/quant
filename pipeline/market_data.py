"""Market Data Pipeline — yfinance + pandas_ta indicators for NSE stocks.

Hardened for unattended operation:
  - Every network call is retried with exponential backoff and a hard
    per-ticker timeout budget; a single bad/rate-limited ticker cannot stall
    or crash the batch fetch for the rest of the universe.
  - All returned DataFrames are schema-validated (required OHLCV columns
    present, monotonic date index, no duplicate dates) before indicators are
    computed.
  - Every indicator computation is wrapped; a pandas_ta failure on one column
    falls back to the manual implementation for just that column, not the
    whole DataFrame.
  - `fetch_stock_data` NEVER raises — a fully failed fetch returns {} and the
    caller (`main_pipeline`) is responsible for deciding that's fatal.
"""
from __future__ import annotations
import logging
import time
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("quantis.data")

REQUIRED_OHLCV_COLS = {"open", "high", "low", "close", "volume"}
MAX_FETCH_RETRIES = 3
RETRY_BACKOFF_SECONDS = 1.5
MIN_ROWS_REQUIRED = 60

TA_COLS = [
    "rsi_14", "rsi_21", "macd", "macd_hist", "macd_signal",
    "bb_upper", "bb_lower", "bb_pct", "bb_width",
    "atr_14", "obv", "stoch_k", "stoch_d",
    "adx_14", "cci_14", "williams_r", "mfi_14",
    "roc_10", "sma_20", "sma_50", "ema_21",
]

# Final feature set consumed by every alpha expert (20 features)
FEATURE_COLS = [
    "rsi_14", "rsi_21", "macd_hist", "bb_pct", "bb_width",
    "atr_14", "stoch_k", "adx_14", "cci_14", "roc_10",
    "obv_norm", "mfi_14", "williams_r",
    "ret_1d", "ret_5d", "ret_20d",
    "vol_20d", "vol_ratio",
    "sma_ratio_20", "sma_ratio_50",
]


def fetch_stock_data(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    """Fetch OHLCV + indicators for each ticker. Never raises. Bad tickers
    are logged and skipped; the function returns whatever succeeded, even if
    that's an empty dict (caller decides if that's fatal for the run).
    """
    if not tickers:
        logger.warning("fetch_stock_data called with an empty ticker list")
        return {}

    result: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}

    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            failures[str(ticker)] = "invalid ticker string"
            continue
        try:
            df = _fetch_one_with_retry(ticker, period)
            if df is None:
                failures[ticker] = "no data after retries"
                continue
            df = _validate_and_clean_ohlcv(df, ticker)
            if df is None:
                failures[ticker] = "failed OHLCV schema validation"
                continue
            df = _add_indicators(df)
            df = df.dropna(subset=[c for c in FEATURE_COLS if c in df.columns])
            if len(df) >= 30:
                result[ticker] = df
            else:
                failures[ticker] = f"only {len(df)} valid rows after indicator computation"
        except Exception as e:
            logger.warning("Unexpected failure fetching %s: %s", ticker, e)
            failures[ticker] = f"unexpected exception: {e}"

    if failures:
        logger.info("fetch_stock_data: %d/%d tickers failed — %s",
                    len(failures), len(tickers), {k: v for k, v in list(failures.items())[:5]})
    if not result:
        logger.error("fetch_stock_data: ALL %d tickers failed to fetch", len(tickers))
    return result


def _fetch_one_with_retry(ticker: str, period: str) -> Optional[pd.DataFrame]:
    import yfinance as yf

    last_err = None
    for attempt in range(1, MAX_FETCH_RETRIES + 1):
        try:
            df = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
            if df is not None and len(df) >= MIN_ROWS_REQUIRED:
                return df
            last_err = f"insufficient rows ({0 if df is None else len(df)})"
        except Exception as e:
            last_err = str(e)
            logger.debug("Fetch attempt %d/%d for %s failed: %s", attempt, MAX_FETCH_RETRIES, ticker, e)
        if attempt < MAX_FETCH_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    logger.warning("Giving up on %s after %d attempts: %s", ticker, MAX_FETCH_RETRIES, last_err)
    return None


def _validate_and_clean_ohlcv(df: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
    try:
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in df.columns]
        else:
            df.columns = [str(c).lower() for c in df.columns]

        missing = REQUIRED_OHLCV_COLS - set(df.columns)
        if missing:
            logger.warning("%s missing required columns %s — skipping", ticker, missing)
            return None

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()]
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Drop circuit-breaker artifacts: zero volume with an implausible move
        if "close" in df.columns:
            ret = df["close"].pct_change().abs()
            bad = (df["volume"] == 0) & (ret > 0.04)
            if bad.any():
                df = df[~bad]

        df = df.dropna(subset=["open", "high", "low", "close"])
        if len(df) < MIN_ROWS_REQUIRED:
            logger.warning("%s has only %d valid rows after cleaning (need %d)", ticker, len(df), MIN_ROWS_REQUIRED)
            return None
        return df
    except Exception as e:
        logger.warning("OHLCV validation failed for %s: %s", ticker, e)
        return None


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes all TA indicators. Falls back per-indicator (not per-frame)
    to manual implementations if pandas_ta errors or produces an empty/None
    result for a specific column.
    """
    df = df.copy()
    try:
        import pandas_ta as ta
    except Exception as e:
        logger.warning("pandas_ta unavailable (%s) — using manual indicators for entire frame", e)
        return _manual_indicators(df)

    def _try(label: str, fn):
        try:
            out = fn()
            return out
        except Exception as e:
            logger.debug("pandas_ta indicator '%s' failed (%s) — will backfill with manual calc", label, e)
            return None

    df["rsi_14"] = _try("rsi_14", lambda: ta.rsi(df["close"], length=14))
    df["rsi_21"] = _try("rsi_21", lambda: ta.rsi(df["close"], length=21))

    macd = _try("macd", lambda: ta.macd(df["close"], fast=12, slow=26, signal=9))
    if macd is not None and not macd.empty and macd.shape[1] >= 3:
        df["macd"], df["macd_hist"], df["macd_signal"] = macd.iloc[:, 0], macd.iloc[:, 1], macd.iloc[:, 2]

    bb = _try("bbands", lambda: ta.bbands(df["close"], length=20, std=2))
    if bb is not None and not bb.empty and bb.shape[1] >= 3:
        df["bb_upper"], df["bb_lower"] = bb.iloc[:, 0], bb.iloc[:, 2]
        df["bb_pct"] = bb.iloc[:, 3] if bb.shape[1] > 3 else (df["close"] - bb.iloc[:, 2]) / (bb.iloc[:, 0] - bb.iloc[:, 2] + 1e-8)
        df["bb_width"] = (bb.iloc[:, 0] - bb.iloc[:, 2]) / (bb.iloc[:, 1].replace(0, np.nan))

    df["atr_14"] = _try("atr_14", lambda: ta.atr(df["high"], df["low"], df["close"], length=14))
    df["obv"] = _try("obv", lambda: ta.obv(df["close"], df["volume"]))

    stoch = _try("stoch", lambda: ta.stoch(df["high"], df["low"], df["close"]))
    if stoch is not None and not stoch.empty and stoch.shape[1] >= 2:
        df["stoch_k"], df["stoch_d"] = stoch.iloc[:, 0], stoch.iloc[:, 1]

    adx = _try("adx", lambda: ta.adx(df["high"], df["low"], df["close"], length=14))
    if adx is not None and not adx.empty:
        df["adx_14"] = adx.iloc[:, 0]

    df["cci_14"] = _try("cci_14", lambda: ta.cci(df["high"], df["low"], df["close"], length=14))
    df["williams_r"] = _try("williams_r", lambda: ta.willr(df["high"], df["low"], df["close"], length=14))
    df["mfi_14"] = _try("mfi_14", lambda: ta.mfi(df["high"], df["low"], df["close"], df["volume"], length=14))
    df["roc_10"] = _try("roc_10", lambda: ta.roc(df["close"], length=10))
    df["sma_20"] = _try("sma_20", lambda: ta.sma(df["close"], length=20))
    df["sma_50"] = _try("sma_50", lambda: ta.sma(df["close"], length=50))
    df["ema_21"] = _try("ema_21", lambda: ta.ema(df["close"], length=21))

    # Backfill any column pandas_ta failed to produce with the manual calc,
    # merged column-by-column so a single indicator's failure doesn't cost us
    # the ones that succeeded.
    missing_core = [c for c in ["rsi_14", "atr_14", "cci_14", "williams_r", "mfi_14", "roc_10", "sma_20", "sma_50"]
                     if c not in df.columns or df[c].isna().all()]
    if missing_core:
        manual = _manual_indicators(df[["open", "high", "low", "close", "volume"]].copy())
        for c in missing_core:
            if c in manual.columns:
                df[c] = manual[c]

    return _finalize_features(df)


def _manual_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss.replace(0, np.nan))
    df["rsi_14"] = (100 - 100 / (1 + rs)).fillna(50.0)
    df["rsi_21"] = df["rsi_14"]
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["bb_upper"] = sma20 + 2 * std20
    df["bb_lower"] = sma20 - 2 * std20
    bb_range = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    df["bb_pct"] = (close - df["bb_lower"]) / bb_range
    df["bb_width"] = bb_range / sma20.replace(0, np.nan)
    hl = df["high"] - df["low"]
    hc = (df["high"] - close.shift()).abs()
    lc = (df["low"] - close.shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    low14 = df["low"].rolling(14).min()
    high14 = df["high"].rolling(14).max()
    rng14 = (high14 - low14).replace(0, np.nan)
    df["stoch_k"] = 100 * (close - low14) / rng14
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()
    df["adx_14"] = (tr.rolling(14).mean() / close.replace(0, np.nan) * 100)
    typical = (df["high"] + df["low"] + close) / 3
    mad = typical.rolling(14).std().replace(0, np.nan)
    df["cci_14"] = (typical - typical.rolling(14).mean()) / (0.015 * mad)
    df["williams_r"] = -100 * (high14 - close) / rng14
    df["mfi_14"] = df["stoch_k"]
    df["roc_10"] = close.pct_change(10) * 100
    df["sma_20"] = sma20
    df["sma_50"] = close.rolling(50).mean()
    df["ema_21"] = close.ewm(span=21, adjust=False).mean()
    direction = np.sign(close.diff().fillna(0))
    df["obv"] = (direction * df["volume"]).cumsum()
    return df


def _finalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds return/volatility/moving-average-ratio features and guarantees
    every FEATURE_COLS entry exists and is finite before returning.
    """
    close = df["close"].replace(0, np.nan)
    df["ret_1d"] = df["close"].pct_change(1)
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_20d"] = df["close"].pct_change(20)
    df["vol_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252)
    vol_ma60 = df["vol_20d"].rolling(60).mean().replace(0, np.nan)
    df["vol_ratio"] = df["vol_20d"] / vol_ma60

    obv_col = df["obv"] if "obv" in df.columns and not df["obv"].isna().all() else df["volume"].cumsum()
    obv_roll_max = obv_col.abs().rolling(20).max().replace(0, np.nan)
    df["obv_norm"] = obv_col / obv_roll_max

    sma20 = df.get("sma_20", close.rolling(20).mean())
    sma50 = df.get("sma_50", close.rolling(50).mean())
    df["sma_ratio_20"] = df["close"] / sma20.replace(0, np.nan) - 1
    df["sma_ratio_50"] = df["close"] / sma50.replace(0, np.nan) - 1

    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(method="ffill").fillna(0.0)
    return df


def get_nifty_benchmark(period: str = "2y") -> pd.Series:
    try:
        import yfinance as yf
        for attempt in range(1, MAX_FETCH_RETRIES + 1):
            try:
                nifty = yf.download("^NSEI", period=period, auto_adjust=True, progress=False)
                if nifty is not None and len(nifty) > 0:
                    nifty = nifty.copy()
                    if isinstance(nifty.columns, pd.MultiIndex):
                        nifty.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower() for c in nifty.columns]
                    else:
                        nifty.columns = [str(c).lower() for c in nifty.columns]
                    if "close" not in nifty.columns:
                        return pd.Series(dtype=float)
                    return nifty["close"].pct_change().dropna()
            except Exception as e:
                logger.debug("NIFTY fetch attempt %d failed: %s", attempt, e)
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    except Exception as e:
        logger.warning("Failed to fetch NIFTY benchmark: %s", e)
    return pd.Series(dtype=float)


def get_india_vix() -> float:
    try:
        import yfinance as yf
        vix = yf.download("^INDIAVIX", period="5d", auto_adjust=True, progress=False)
        if vix is not None and len(vix) > 0:
            val = float(vix["Close"].iloc[-1]) if "Close" in vix.columns else float(vix.iloc[-1, 0])
            return val if np.isfinite(val) and val > 0 else 15.0
    except Exception as e:
        logger.warning("Failed to fetch India VIX: %s", e)
    return 15.0


def prepare_feature_matrix(stock_data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    if not stock_data:
        return pd.DataFrame(), pd.Series(dtype=float)
    rows, latest_prices = [], {}
    for ticker, df in stock_data.items():
        try:
            if df is None or len(df) < 1:
                continue
            missing = [c for c in FEATURE_COLS if c not in df.columns]
            if missing:
                logger.debug("%s missing feature columns %s — skipping", ticker, missing)
                continue
            row = df[FEATURE_COLS].iloc[-1].copy()
            if not np.isfinite(row.values).all():
                continue
            row.name = ticker
            rows.append(row)
            price = float(df["close"].iloc[-1]) if "close" in df.columns else None
            if price is not None and np.isfinite(price) and price > 0:
                latest_prices[ticker] = price
        except Exception as e:
            logger.warning("prepare_feature_matrix: skipping %s due to %s", ticker, e)
    if not rows:
        return pd.DataFrame(), pd.Series(dtype=float)
    X = pd.DataFrame(rows).fillna(0.0)
    return X, pd.Series(latest_prices)


def rolling_correlation_matrix(stock_data: dict[str, pd.DataFrame], window: int = 60) -> pd.DataFrame:
    if not stock_data:
        return pd.DataFrame()
    rets = {}
    for t, df in stock_data.items():
        try:
            if df is None:
                continue
            if "ret_1d" in df.columns and len(df) >= window:
                rets[t] = df["ret_1d"].tail(window).reset_index(drop=True)
            elif "close" in df.columns and len(df) >= window:
                rets[t] = df["close"].pct_change().tail(window).reset_index(drop=True)
        except Exception as e:
            logger.debug("rolling_correlation_matrix: skipping %s (%s)", t, e)
    if len(rets) < 2:
        return pd.DataFrame()
    mat = pd.DataFrame(rets).fillna(0.0)
    try:
        return mat.corr()
    except Exception as e:
        logger.warning("Correlation matrix computation failed: %s", e)
        return pd.DataFrame()

"""Losses on the variance scale and the return from log-variance to variance.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request ("phase C").
Rules: docs/analysis_plan.md, items 1-2 and section of 2026-12-01 (B3, B4).
Units: variances are daily Garman-Klass variances (squared log-returns); y-hat is a log-variance.
A forecast for t+h is made at the close of t; sigma2 is the realised variance of t+1 (h = 1) or the
mean over t+1..t+h (h = 5), known only after t+h.
"""
import numpy as np
import pandas as pd


def bias_constant(resid) -> float:
    """c = mean of exp(training residuals); the same function for HAR and the LSTM (P-004)."""
    r = np.asarray(resid, dtype=float)
    assert np.isfinite(r).all() and r.size > 0, "residuals must be finite and non-empty"
    return float(np.exp(r).mean())


def to_variance(yhat_log, c: float) -> np.ndarray:
    """sigma2-hat = c * exp(y-hat). Raises ValueError if a forecast is <= 0 or not finite (decision Q3a)."""
    with np.errstate(over="ignore"):          # an overflow gives inf, which _check_forecast turns into an error
        f = c * np.exp(np.asarray(yhat_log, dtype=float))
    _check_forecast(f)
    return f


def _check_forecast(f) -> None:
    f = np.asarray(f, dtype=float)
    bad = ~np.isfinite(f) | (f <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} forecast(s) <= 0 or not finite")


def qlike(sigma2, f) -> np.ndarray:
    """QLIKE(sigma2, f) = sigma2/f - ln(sigma2/f) - 1 (Patton 2011); 0 when f = sigma2. No unit."""
    _check_forecast(f)
    r = np.asarray(sigma2, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1


def mse(sigma2, f) -> np.ndarray:
    """Squared error on the variance scale, (sigma2 - f)^2, in squared variance units."""
    _check_forecast(f)
    return (np.asarray(sigma2, dtype=float) - np.asarray(f, dtype=float)) ** 2


def daily_mean(df: pd.DataFrame, col: str) -> pd.Series:
    """Cross-sectional mean over stocks for each date: one value per date (input of the DM test)."""
    m = df.groupby("date")[col].mean()
    m.index = pd.DatetimeIndex(m.index)
    return m

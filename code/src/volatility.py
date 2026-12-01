"""Garman-Klass variance, floor, forecast targets and HAR features.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("02_clean_merge: GK, floor, targets h = 1 and 5, HAR features"), reviewed by Dylan.
Formulas from references/plan.md (Target and HAR). Every function expects a panel
sorted by (ticker, date) and works ticker by ticker, so no value crosses two stocks.
"""
import numpy as np
import pandas as pd

from .config import HAR_LAGS, VAR_FLOOR

GK_C = 2 * np.log(2) - 1  # 0.3863


def gk_variance(df: pd.DataFrame) -> pd.Series:
    """0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2, one value per row (daily variance)."""
    return 0.5 * np.log(df["high"] / df["low"]) ** 2 - GK_C * np.log(df["close"] / df["open"]) ** 2


def apply_floor(v: pd.Series, floor: float = VAR_FLOOR) -> tuple[pd.Series, pd.Series]:
    """Replace variances below `floor` by `floor`; return (floored variance, mask)."""
    mask = v < floor
    return v.where(~mask, floor), mask


def _check_sorted(panel: pd.DataFrame) -> None:
    assert panel["ticker"].is_monotonic_increasing, "panel must be sorted by ticker"
    assert panel.groupby("ticker")["date"].apply(lambda d: d.is_monotonic_increasing).all(), \
        "dates must increase within each ticker"


def targets(panel: pd.DataFrame, col: str = "gk") -> pd.DataFrame:
    """y1 = ln v(t+1); y5 = ln(mean of v(t+1), ..., v(t+5)): log of the mean, direct forecast."""
    _check_sorted(panel)
    g = panel.groupby("ticker")[col]
    y1 = np.log(g.shift(-1))
    # rolling mean at t+5 covers t+1..t+5; shift(-5) puts it on row t
    y5 = np.log(g.transform(lambda s: s.rolling(5).mean().shift(-5)))
    return pd.DataFrame({"y1": y1, "y5": y5}, index=panel.index)


def har_features(panel: pd.DataFrame, col: str = "gk") -> pd.DataFrame:
    """rv_k = ln(mean of the k last variances up to and including t), k in (1, 5, 22)."""
    _check_sorted(panel)
    g = panel.groupby("ticker")[col]
    out = {f"rv{k}": np.log(g.transform(lambda s, k=k: s.rolling(k).mean())) for k in HAR_LAGS}
    return pd.DataFrame(out, index=panel.index)

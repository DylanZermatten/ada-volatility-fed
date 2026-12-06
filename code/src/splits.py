"""Walk-forward split of one training window (purge, validation, weights, normalisation).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("splits.py: first window of the plan's rule"), reviewed by Dylan.
Rule (references/plan.md, Protocole principal): an origin t enters if the end of its
target (t+h) is <= Dec 31 before the test year; validation = last 252 common dates of
that purged sample; weights use origins whose target ends before the first validation date.
"""
import numpy as np
import pandas as pd

from .config import VAL_DATES


def window_split(panel: pd.DataFrame, h: int, test_year: int, require_test: bool = True) -> dict:
    """Boolean masks (train, val, test) over panel rows for horizon h; panel sorted by (ticker, date).
    require_test=False allows a panel that stops before the test year (tuning: validation only)."""
    y = panel[f"y{h}"]
    usable = panel["rv22"].notna() & y.notna()            # same origins as HAR
    target_end = panel.groupby("ticker")["date"].shift(-h)
    cutoff = pd.Timestamp(f"{test_year - 1}-12-31")
    purged = usable & (target_end <= cutoff)
    dates = np.sort(panel.loc[purged, "date"].unique())
    n_tickers = panel.loc[purged, "ticker"].nunique()
    per_date = panel.loc[purged].groupby("date")["ticker"].nunique()
    common = per_date.index[per_date == n_tickers]       # dates where every stock is present
    val_dates = common[-VAL_DATES:]
    val = purged & panel["date"].isin(val_dates)
    train = purged & (target_end < val_dates[0])
    test = usable & (panel["date"].dt.year == test_year)
    # date checks
    assert len(val_dates) == VAL_DATES and len(dates) > VAL_DATES
    assert panel.loc[train | val, "date"].max() <= cutoff
    assert target_end[train].max() < panel.loc[val, "date"].min()
    assert target_end[val].max() <= cutoff
    assert (cutoff < panel.loc[test, "date"].min()) if test.any() else not require_test, "no test rows"
    assert not (train & val).any() and not ((train | val) & test).any()
    # purged: every usable origin whose target ends by the cutoff, before the train / validation split; it also
    # holds the h last origins before validation, whose target reaches into it (R5, Codex review of 5.12, B3)
    return {"train": train, "val": val, "test": test, "purged": purged, "val_start": val_dates[0], "cutoff": cutoff}


def norm_stats(panel: pd.DataFrame, train: pd.Series, col: str = "gk", window: int = 22) -> pd.DataFrame:
    """Per-ticker mean and std of ln v over the union of the windows of the training origins only.

    A training origin t sees ln v from t-21 to t, so the rows used run from 21 rows before the first
    training origin to the last training origin of the ticker; no validation or test date enters, and
    no date before the first window either (review of 2026-12-02, point 3).
    """
    seen, last = window_rows(panel, train, window)
    logv = np.log(panel[col])
    stats = logv[seen].groupby(panel.loc[seen, "ticker"]).agg(["mean", "std"])
    stats["last_train"] = panel["date"].to_numpy()[last.reindex(stats.index).to_numpy()]
    return stats


def window_rows(panel: pd.DataFrame, train: pd.Series, window: int = 22) -> tuple:
    """Rows seen by the training windows: per ticker, from 21 rows before the first training origin to the
    last training origin. Returns (boolean array over panel rows, last training row position per ticker)."""
    pos = pd.Series(np.arange(len(panel)), index=panel.index)
    tr = pos[train.to_numpy()]
    first = tr.groupby(panel.loc[train, "ticker"]).min()
    last = tr.groupby(panel.loc[train, "ticker"]).max()
    tick = panel["ticker"].to_numpy()
    assert (tick[(first - (window - 1)).to_numpy()] == first.index.to_numpy()).all(), "first window crosses tickers"
    lo = pd.Series(tick).map(first - (window - 1)).to_numpy()
    hi = pd.Series(tick).map(last).to_numpy()
    p = pos.to_numpy()
    return (p >= lo) & (p <= hi), last


def revision_split(panel: pd.DataFrame, h: int, test_year: int, start: str = "2008-02-20") -> dict:
    """Sample of the revision comparison (dated note of 2026-12-01, Q10a): origins from `start`, purged
    (target ends by 31 December before the test year), no validation hold-out; test = the test year."""
    y = panel[f"y{h}"]
    usable = panel["rv22"].notna() & y.notna()
    target_end = panel.groupby("ticker")["date"].shift(-h)
    cutoff = pd.Timestamp(f"{test_year - 1}-12-31")
    train = usable & (panel["date"] >= pd.Timestamp(start)) & (target_end <= cutoff)
    test = usable & (panel["date"].dt.year == test_year)
    assert target_end[train].max() <= cutoff < panel.loc[test, "date"].min()
    return {"train": train, "test": test}

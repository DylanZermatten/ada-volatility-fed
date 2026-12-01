"""A5: the target window (trading days t+1..t+h) and the indicator window cover the same days.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request.
Method: on the real trading days, give variance 1 to every day except a meeting day M (variance 1e6),
then build y_h with `targets()`. y_h at t is large exactly when M lies in t+1..t+h, which must be
exactly where fomc_next_h (or sep_next_h for a SEP publication day) equals 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src.config import RAW  # noqa: E402
from src.volatility import targets  # noqa: E402


@pytest.fixture(scope="module")
def dates():
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])["date"]
    return pd.DatetimeIndex(np.sort(d.unique()))


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("event, kind", [("2008-01-30", "fomc"), ("2008-02-20", "sep"),  # SEP with minutes
                                         ("2015-12-16", "fomc"), ("2025-03-19", "sep")])
def test_target_and_indicator_windows_match(dates, event, kind, h):
    event = pd.Timestamp(event)
    panel = pd.DataFrame({"ticker": "AAA", "date": dates, "gk": np.where(dates == event, 1e6, 1.0)})
    hit = targets(panel)[f"y{h}"].to_numpy() > 1.0                    # ln(mean) > 1 only if M is in t+1..t+h
    f = ff.fomc_next_h if kind == "fomc" else ff.sep_next_h
    ind = f(dates, h).to_numpy() == 1
    near = (dates >= event - pd.Timedelta(days=30)) & (dates <= event + pd.Timedelta(days=30))
    assert hit[near].sum() == h and (hit[near] == ind[near]).all()

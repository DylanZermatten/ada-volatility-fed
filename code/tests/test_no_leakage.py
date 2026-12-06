"""Leakage test no. 6 of the plan (references/plan.md, Fuites): the choice of the 100 stocks uses only the volume of the
first year (2002). Tests 1-5 live in test_volatility.py, test_splits_models.py and test_fed_features.py (P-019).
Known limit, not tested here: eligibility (current index member with a full history since 2002) uses future
information; this is the declared survivorship bias (E-010).

Origin: written by Claude Code (Anthropic) on 2026-12-06 at Dylan Zermatten's request ("fill the code gaps before the
paper: P-019 leakage test no. 6"). Run: pytest code/tests -q
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW, SEED  # noqa: E402
from src.get_data import select_universe  # noqa: E402


@pytest.fixture(scope="module")
def inputs():
    prices = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date", "ticker", "close", "volume"], parse_dates=["date"])
    report = pd.read_csv(RAW / "data_quality.csv", parse_dates=["first_date", "last_date"])
    universe = pd.read_csv(RAW / "universe.csv")
    return prices, report, universe


def chosen(prices, report, universe) -> list:
    return select_universe(prices, report, universe[["ticker", "name", "sector"]])["ticker"].tolist()


def test_selection_reproduces_universe(inputs):
    prices, report, universe = inputs
    assert chosen(prices, report, universe) == universe["ticker"].tolist()


def test_selection_ignores_data_after_first_year(inputs):
    """Random prices and volumes from 2003 on (same rows, so coverage is unchanged) leave the 100 stocks unchanged."""
    prices, report, universe = inputs
    rng = np.random.default_rng(SEED)
    later = prices["date"].dt.year > 2002
    p = prices.copy()
    p.loc[later, "volume"] = rng.integers(1, 10**9, later.sum())
    p.loc[later, "close"] = rng.uniform(1, 1000, later.sum())
    assert chosen(p, report, universe) == universe["ticker"].tolist()


def test_selection_reacts_to_first_year_volume(inputs):
    """Control: raising the 2002 volume of a stock left out puts it in, so the test above can fail."""
    prices, report, universe = inputs
    out = sorted(set(report.loc[report["coverage"] >= 0.99, "ticker"]) - set(universe["ticker"]))[0]
    p = prices.copy()
    m = (p["ticker"] == out) & (p["date"].dt.year == 2002)
    p.loc[m, "volume"] = p.loc[m, "volume"] * 1e6
    assert out in chosen(p, report, universe)

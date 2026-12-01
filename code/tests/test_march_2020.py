"""March 2020: the cancelled meeting of 17-18 March, with its announced SEP, stays on the calendar (Q1b, Q8b).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402

DAYS = pd.DatetimeIndex(["2020-03-09", "2020-03-10", "2020-03-11", "2020-03-12", "2020-03-13",
                         "2020-03-16", "2020-03-17", "2020-03-18", "2020-03-19", "2020-03-20"])


def test_cancelled_meeting_is_scheduled_with_announced_sep():
    cal = ff.load_calendar().set_index("date")
    row = cal.loc[pd.Timestamp("2020-03-18")]
    assert (row["scheduled"], row["sep"], row["cancelled"]) == (1, 1, 1) and cal["cancelled"].sum() == 1


def test_indicators_march_2020():
    assert list(ff.fomc_next_h(DAYS, 1)) == [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert list(ff.fomc_next_h(DAYS, 5)) == [0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
    assert list(ff.sep_next_h(DAYS, 1)) == [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert list(ff.sep_next_h(DAYS, 5)) == [0, 0, 1, 1, 1, 1, 1, 0, 0, 0]


def test_sep_rev_unchanged_in_march_2020():
    from src.config import RAW
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])["date"]
    x = ff.sep_rev(pd.DatetimeIndex(sorted(d.unique())), 2020)
    assert (x["2020-03-01":"2020-05-31"] == 0).all()                  # no publication, no revision
    assert x["2020-06-10"] == ff.revision_index(2020)[pd.Timestamp("2020-06-10")]
    assert ff.sep_grid()["unemp"].index.get_loc(pd.Timestamp("2020-06-10")) - 1 == \
        ff.sep_grid()["unemp"].index.get_loc(pd.Timestamp("2019-12-11"))  # June 2020 vs Dec. 2019

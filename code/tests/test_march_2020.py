"""March 2020: the cancelled meeting of 17-18 March, with its announced SEP, stays on the calendar file (Q1b,
Q8b), and the indicators follow what was public at each close (Q20a of 2026-12-02: cancellation public on 15.03).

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
    """Q20a: the meeting counts at the closes up to Fri. 13 March; from the close of Mon. 16 March it is cancelled."""
    assert list(ff.fomc_next_h(DAYS, 1)) == [0] * 10
    assert list(ff.fomc_next_h(DAYS, 5)) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    assert list(ff.sep_next_h(DAYS, 1)) == [0] * 10
    assert list(ff.sep_next_h(DAYS, 5)) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]


def test_q20_values_required_by_the_brief():
    x5, x1 = ff.fomc_next_h(DAYS, 5), ff.fomc_next_h(DAYS, 1)
    assert (x5["2020-03-13"], x5["2020-03-16"], x5["2020-03-17"], x1["2020-03-17"]) == (1, 0, 0, 0)
    s5, s1 = ff.sep_next_h(DAYS, 5), ff.sep_next_h(DAYS, 1)
    assert (s5["2020-03-13"], s5["2020-03-16"], s5["2020-03-17"], s1["2020-03-17"]) == (1, 0, 0, 0)


def test_q20_emergency_meeting_of_15_march_is_not_scheduled():
    cal = ff.load_calendar().set_index("date")
    assert cal.loc[pd.Timestamp("2020-03-15"), "scheduled"] == 0 and cal.loc[pd.Timestamp("2020-03-15"), "sep"] == 0
    assert ff.CANCELLATION_PUBLIC == {pd.Timestamp("2020-03-18"): pd.Timestamp("2020-03-15")}


def test_q20_other_meetings_unchanged():
    """Only the cancelled meeting is affected: elsewhere the indicator equals the plain advance calendar."""
    from src.config import RAW
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])["date"]   # versioned raw data
    d = pd.DatetimeIndex(sorted(d.unique()))
    cal = ff.load_calendar()
    for h in (1, 5):
        new = ff.fomc_next_h(d, h, cal)
        old = ff._next_h(d, cal.loc[cal["scheduled"] == 1, "date"], h).rename(new.name)
        diff = new.index[new != old]
        assert set(diff) <= set(pd.date_range("2020-03-16", "2020-03-17")) and len(diff) == (2 if h == 5 else 1)


def test_sep_rev_unchanged_in_march_2020():
    from src.config import RAW
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])["date"]
    x = ff.sep_rev(pd.DatetimeIndex(sorted(d.unique())), 2020)
    assert (x["2020-03-01":"2020-05-31"] == 0).all()                  # no publication, no revision
    assert x["2020-06-10"] == ff.revision_index(2020)[pd.Timestamp("2020-06-10")]
    assert ff.sep_grid()["unemp"].index.get_loc(pd.Timestamp("2020-06-10")) - 1 == \
        ff.sep_grid()["unemp"].index.get_loc(pd.Timestamp("2019-12-11"))  # June 2020 vs Dec. 2019

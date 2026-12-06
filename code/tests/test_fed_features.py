"""Tests of code/src/fed_features.py (run: pytest code/tests -q). Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("tests: revisions by hand, first appearance, 76 publications, leakage 4 and 5, indicators by hand").
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src.config import RAW  # noqa: E402

T = pd.Timestamp

@pytest.fixture(scope="module")
def dates():
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])["date"]
    return pd.DatetimeIndex(np.sort(d.unique()))


@pytest.fixture(scope="module")
def revs():
    return ff.revisions(ff.sep_grid())


def raw_value(series, pub, year):
    d = pd.read_csv(RAW / f"sep_{series}.csv", parse_dates=["realtime_start", "date"])
    d = d[(d["date"].dt.year == year) & (d["realtime_start"] <= pub)]
    return d.sort_values("realtime_start")["value"].iloc[-1]


def test_76_publications(revs):
    assert all(len(r) == 76 for r in revs.values()) and len(ff.revision_index(2016, revs)) == 75


def test_revisions_by_hand(revs):
    manual = pd.read_csv(RAW / "sep_manual_2015-12-16.csv")
    m2016 = manual.query("series == 'unemp' and date == '2016-01-01'")["value"].item()      # 4.7
    assert revs["unemp"].loc[T("2015-12-16"), 2016] == pytest.approx(m2016 - raw_value("unemp", T("2015-09-17"), 2016))
    by_hand = raw_value("gdp", T("2008-02-20"), 2008) - raw_value("gdp", T("2007-11-20"), 2008)
    assert revs["gdp"].loc[T("2008-02-20"), 2008] == pytest.approx(by_hand)


def test_first_appearance_is_nan(revs):
    assert np.isnan(revs["unemp"].loc[T("2015-09-17"), 2018])      # 2018 first projected in Sept. 2015
    assert revs["unemp"].loc[T("2007-11-20")].isna().all()          # first publication
    g = ff.sep_grid()["unemp"]                                       # explicit empty value never carried
    assert g.loc[g.index >= T("2016-03-16"), 2015].isna().all() and g.loc[T("2015-12-16"), 2015] == 5.0


def test_sd_uses_only_training_publications(revs):
    changed = {s: r.copy() for s, r in revs.items()}
    for r in changed.values():
        r.loc[r.index >= T("2016-01-01")] *= 100
    pd.testing.assert_series_equal(ff.train_sd(revs, 2016), ff.train_sd(changed, 2016))


def test_leak4_no_signal_before_publication(dates, revs):
    x = ff.sep_rev(dates, 2016, revs)
    R = ff.revision_index(2016, revs)
    for t in x.index[x > 0]:
        k = R.index[R.index <= t].max()                              # last publication up to t
        assert x[t] == R[k] and dates.get_loc(t) - dates.searchsorted(k) < 5
    assert (x[x.index < R.index.min()] == 0).all() and (x > 0).sum() == 5 * len(R)


def test_leak5_unscheduled_meeting_ignored(dates):
    cal = ff.load_calendar()
    fake = pd.DataFrame({"date": [T("2012-05-15")], "start_date": [T("2012-05-15")], "scheduled": [0],
                         "sep": [1], "minutes_release": [pd.NaT], "source_url": ["test"]})
    more = pd.concat([cal, fake]).sort_values("date")
    for h in (1, 5):
        pd.testing.assert_series_equal(ff.fomc_next_h(dates, h, cal), ff.fomc_next_h(dates, h, more))
        pd.testing.assert_series_equal(ff.sep_next_h(dates, h, cal), ff.sep_next_h(dates, h, more))


@pytest.mark.parametrize("meeting, publication, before1, before5, pub5", [
    # 2008: SEP published with the minutes on 2008-02-20 (Feb. 18 was a holiday)
    ("2008-01-30", "2008-02-20", ["2008-01-29"], ["2008-01-23", "2008-01-29"], ["2008-02-12", "2008-02-19"]),
    ("2015-12-16", "2015-12-16", ["2015-12-15"], ["2015-12-09", "2015-12-15"], ["2015-12-09", "2015-12-15"]),
    ("2025-03-19", "2025-03-19", ["2025-03-18"], ["2025-03-12", "2025-03-18"], ["2025-03-12", "2025-03-18"]),
])
def test_indicators_by_hand(dates, meeting, publication, before1, before5, pub5):
    win = lambda a, b: dates[(dates >= a) & (dates <= b)]  # noqa: E731
    near = win(T(meeting) - pd.Timedelta(days=40), T(publication) + pd.Timedelta(days=10))
    f1, f5, s1, s5 = (f(dates, h)[near] for f in (ff.fomc_next_h, ff.sep_next_h) for h in (1, 5))
    assert list(f1.index[(f1 == 1) & (f1.index < T(meeting))]) == [T(before1[0])]
    assert list(f5.index[(f5 == 1) & (f5.index < T(meeting))]) == list(win(*before5))
    assert len(win(*before5)) == 5 and len(win(*pub5)) == 5
    assert list(s5.index[(s5 == 1) & (s5.index < T(publication))]) == list(win(*pub5))
    assert list(s1.index[(s1 == 1) & (s1.index < T(publication))]) == [win(*pub5)[-1]]
    assert f1[T(meeting)] == 0 and s1[T(publication)] == 0              # the event day itself is t, not t+1


def test_sep_next_zero_before_first_sep(dates):
    """No SEP event is known before the press release of 14.11.2007, 9:10 a.m. (Codex review of 5.12, B2)."""
    for h in (1, 5):
        assert (ff.sep_next_h(dates, h)[dates < T("2007-11-14")] == 0).all()


def test_first_sep_counts_from_its_announcement(dates):
    """Close of 13.11.2007: the first SEP (published 20.11) was not yet announced; close of 14.11: it was."""
    s5, s1 = ff.sep_next_h(dates, 5), ff.sep_next_h(dates, 1)
    assert s5[T("2007-11-13")] == 0 and s5[T("2007-11-14")] == 1
    assert list(s5.index[(s5 == 1) & (s5.index < T("2007-11-20"))]) == [T(d) for d in
                                                                        ("2007-11-14", "2007-11-15", "2007-11-16", "2007-11-19")]
    assert s1[T("2007-11-19")] == 1 and s1[T("2007-11-16")] == 0 and s5[T("2007-11-20")] == 0


def test_minutes_release_used_by_sep_next_is_coherent():
    """Codex review of 5.12, m5: the minutes dates that sep_next_h uses (SEP meetings before 27.04.2011) all fall
    20 or 21 days after the meeting. The only incoherent row of the raw calendar (meeting of 9.12.2026, minutes
    read as 19.02.2025, future meeting at the snapshot date) is never used."""
    cal = ff.load_calendar()
    used = cal[(cal["sep"] == 1) & (cal["scheduled"] == 1) & (cal["date"] < ff.SEP_ON_MEETING_DAY)]
    gap = (used["minutes_release"] - used["date"]).dt.days
    assert len(used) > 0 and gap.between(20, 21).all(), gap.describe()
    bad = cal[cal["minutes_release"] < cal["date"]]
    assert list(bad["date"]) == [T("2026-12-09")]

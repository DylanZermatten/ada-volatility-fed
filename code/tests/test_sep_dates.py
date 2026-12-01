"""SEP publication dates against a hard-coded reference list (A1, 2026-12-01).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("compare the SEP dates to the Fed's official calendar, with the source in a comment").
Source of the reference list, read on 2026-12-01:
- meetings with a Summary of Economic Projections: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
  (2021-2026, meetings marked "*") and the yearly pages https://www.federalreserve.gov/monetarypolicy/fomchistoricalYYYY.htm
  (2007-2020, meetings with "SEP" or "Projection materials" links);
- before 27 April 2011 the SEP was released with the minutes (date "Released ..." on the same pages);
  see also https://www.federalreserve.gov/newsevents/pressreleases/monetary20110427b.htm.
December 2015 is absent from ALFRED and added from the Fed tables (data/raw/sep_manual_2015-12-16.csv).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src.config import RAW  # noqa: E402

WITH_MINUTES = [  # (meeting, release of the minutes = SEP publication)
    ("2007-10-31", "2007-11-20"), ("2008-01-30", "2008-02-20"), ("2008-04-30", "2008-05-21"),
    ("2008-06-25", "2008-07-16"), ("2008-10-29", "2008-11-19"), ("2009-01-28", "2009-02-18"),
    ("2009-04-29", "2009-05-20"), ("2009-06-24", "2009-07-15"), ("2009-11-04", "2009-11-24"),
    ("2010-01-27", "2010-02-17"), ("2010-04-28", "2010-05-19"), ("2010-06-23", "2010-07-14"),
    ("2010-11-03", "2010-11-23"), ("2011-01-26", "2011-02-16"),
]
ON_MEETING_DAY = [
    "2011-04-27", "2011-06-22", "2011-11-02", "2012-01-25", "2012-04-25", "2012-06-20",
    "2012-09-13", "2012-12-12", "2013-03-20", "2013-06-19", "2013-09-18", "2013-12-18",
    "2014-03-19", "2014-06-18", "2014-09-17", "2014-12-17", "2015-03-18", "2015-06-17",
    "2015-09-17", "2015-12-16", "2016-03-16", "2016-06-15", "2016-09-21", "2016-12-14",
    "2017-03-15", "2017-06-14", "2017-09-20", "2017-12-13", "2018-03-21", "2018-06-13",
    "2018-09-26", "2018-12-19", "2019-03-20", "2019-06-19", "2019-09-18", "2019-12-11",
    "2020-06-10", "2020-09-16", "2020-12-16", "2021-03-17", "2021-06-16", "2021-09-22",
    "2021-12-15", "2022-03-16", "2022-06-15", "2022-09-21", "2022-12-14", "2023-03-22",
    "2023-06-14", "2023-09-20", "2023-12-13", "2024-03-20", "2024-06-12", "2024-09-18",
    "2024-12-18", "2025-03-19", "2025-06-18", "2025-09-17", "2025-12-10", "2026-03-18",
    "2026-06-17", "2026-09-16",
]
REFERENCE = sorted(pd.Timestamp(p) for _, p in WITH_MINUTES) + [pd.Timestamp(d) for d in ON_MEETING_DAY]


def test_reference_has_76_dates_and_75_revisions():
    assert len(REFERENCE) == 76 == len(set(REFERENCE))
    assert len(ff.revision_index(2016)) == 75                    # the first publication has no revision
    assert ff.revision_index(2016).index.min() == pd.Timestamp("2008-02-20")


def test_alfred_vintages_are_sep_publications():
    alfred = set()
    for s in ff.SERIES:                                           # every vintage date of the 4 series
        alfred |= set(pd.read_csv(RAW / f"sep_{s}.csv", parse_dates=["realtime_start"])["realtime_start"])
    assert alfred == set(REFERENCE) - {ff.MANUAL_DATE}            # no correction vintage, no missing release
    assert list(ff.sep_grid()["unemp"].index) == REFERENCE


def test_calendar_matches_reference():
    cal = ff.load_calendar()
    pub = ff.sep_publication_dates(cal[cal["cancelled"] == 0])   # held meetings = actual publications
    assert sorted(pub[pub <= pd.Timestamp("2026-11-02")]) == REFERENCE
    announced = ff.sep_publication_dates(cal[cal["cancelled"] == 1])  # SEP announced, meeting cancelled
    assert list(announced) == [pd.Timestamp("2020-03-18")]
    cal = ff.load_calendar().set_index("date")
    for meeting, release in WITH_MINUTES:
        assert cal.loc[meeting, "minutes_release"] == pd.Timestamp(release)

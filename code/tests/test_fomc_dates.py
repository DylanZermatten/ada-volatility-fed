"""Tests of the FOMC date parser in code/src/get_data.py (offline).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("FOMC calendar from the Fed website"), reviewed by Dylan.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.get_data import meeting_dates  # noqa: E402

T = pd.Timestamp


@pytest.mark.parametrize("when, year, start, end", [
    ("January 29-30", 2008, T("2008-01-29"), T("2008-01-30")),
    ("March 19", 2002, T("2002-03-19"), T("2002-03-19")),
    ("July 31-August 1", 2012, T("2012-07-31"), T("2012-08-01")),
    ("Apr/May 30-1", 2024, T("2024-04-30"), T("2024-05-01")),
    ("Jan/Feb 31-1", 2017, T("2017-01-31"), T("2017-02-01")),
    ("March 17-18*", 2026, T("2026-03-17"), T("2026-03-18")),
    ("October 16 (unscheduled)", 2013, T("2013-10-16"), T("2013-10-16")),
    ("August 22 (notation vote)", 2025, T("2025-08-22"), T("2025-08-22")),
    ("March 10 Conference Call", 2008, T("2008-03-10"), T("2008-03-10")),
])
def test_meeting_dates(when, year, start, end):
    assert meeting_dates(when, year) == (start, end)

"""Fed variables: FOMC calendar indicators and the size of SEP revisions.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("fed_features.py: SEP grid, revisions, R_k, sep_rev, fomc_next_h, sep_next_h"), reviewed by Dylan.
Rules: e-mail to the supervisor of 13 Nov. 2026 and docs/analysis_plan.md (item 12).
Units and timing: projections in percentage points; revisions in points; R_k and sep_rev have no unit
(multiples of the training std). fomc_next_h / sep_next_h are 0/1 and known at the close of t because
the calendar is published in advance; sep_rev is known at the close of the publication day (release at 2 p.m.).
"""
import numpy as np
import pandas as pd

from .config import RAW, SEP_SIGNAL_DAYS
SERIES = ("unemp", "gdp", "pce", "core_pce")
MANUAL_DATE = pd.Timestamp("2015-12-16")      # SEP missing from ALFRED, typed from the Fed tables
FIRST_SEP, SEP_ON_MEETING_DAY = pd.Timestamp("2007-11-20"), pd.Timestamp("2011-04-27")
_REMOVED = np.inf                              # marks an explicit empty value of ALFRED


def sep_grid() -> dict:
    """Per series: publication x target year, carried forward; an explicit empty value is never carried."""
    raw = {s: pd.read_csv(RAW / f"sep_{s}.csv", parse_dates=["realtime_start", "date"]) for s in SERIES}
    pubs = sorted(set().union(*(set(d["realtime_start"]) for d in raw.values())))
    manual = pd.read_csv(RAW / "sep_manual_2015-12-16.csv", parse_dates=["date"])
    grid = {}
    for s, d in raw.items():
        g = (d.assign(value=d["value"].fillna(_REMOVED), year=d["date"].dt.year)
             .pivot(index="realtime_start", columns="year", values="value")
             .reindex(pubs).ffill())                # ALFRED vintages only, so Dec. 2015 does not leak forward
        m = manual[manual["series"] == s]
        g.loc[MANUAL_DATE] = pd.Series(m["value"].to_numpy(), index=m["date"].dt.year.to_numpy())
        grid[s] = g.sort_index().replace(_REMOVED, np.nan)
        assert len(grid[s]) == 76 and not grid[s].index.duplicated().any()
    years = sorted(set().union(*(g.columns for g in grid.values())))
    return {s: g.reindex(columns=years) for s, g in grid.items()}


def revisions(grid: dict) -> dict:
    """Projection at k minus projection at k-1, same target year; first appearance = NaN."""
    return {s: g - g.shift(1) for s, g in grid.items()}


def train_sd(revs: dict, as_of_year: int, exclude=(), before=None) -> pd.Series:
    """Std of all revisions of each series published before 1 January of `as_of_year`, or before the
    date `before` when given (e.g. the first validation date of an LSTM window; review of 2026-12-02).

    `exclude`: publication dates left out of the std (June 2020 robustness, analysis plan B1)."""
    cut = pd.Timestamp(before) if before is not None else pd.Timestamp(f"{as_of_year}-01-01")
    keep = lambda r: (r.index < cut) & ~r.index.isin(pd.DatetimeIndex(exclude))  # noqa: E731
    return pd.Series({s: np.nanstd(r[keep(r)].to_numpy(), ddof=1) for s, r in revs.items()})


def revision_index(as_of_year: int, revs: dict | None = None, exclude=(), before=None) -> pd.Series:
    """R_k: mean over the 4 series and the common target years of |revision| / training std."""
    revs = revs if revs is not None else revisions(sep_grid())
    sd = train_sd(revs, as_of_year, exclude, before)
    scaled = {s: r.abs() / sd[s] for s, r in revs.items()}
    common = np.logical_and.reduce([v.notna().to_numpy() for v in scaled.values()])
    stack = np.where(common, np.stack([v.to_numpy() for v in scaled.values()]), 0.0)  # series x pubs x years
    n = common.sum(axis=1).astype(float)                                  # common target years per pub
    per_pub = (stack.sum(axis=2) / np.where(n > 0, n, np.nan)).mean(axis=0)   # NaN if no common year
    out = pd.Series(per_pub, index=next(iter(revs.values())).index, name="R")
    assert out.isna().sum() == 1 and out.isna().iloc[0], "only the first publication may lack a revision"
    return out.dropna()                                                   # drops 2007-11-20 only


def sep_rev(dates, as_of_year: int, revs: dict | None = None, exclude=(), before=None) -> pd.Series:
    """x_t (no unit) = R_k on the 5 closes starting with the close of publication day k; 0 elsewhere.

    Known at the close of t: R_k uses publications up to k and a std from publications before `as_of_year`."""
    dates, x = pd.DatetimeIndex(dates), np.zeros(len(dates))
    for day, r in revision_index(as_of_year, revs, exclude, before).items():
        i = int(dates.searchsorted(day))            # publication day, or the next close if closed
        if i < len(dates):
            assert (x[i:i + SEP_SIGNAL_DAYS] == 0).all(), f"overlapping SEP signals at {day.date()}"
            x[i:i + SEP_SIGNAL_DAYS] = r
    return pd.Series(x, index=dates, name=f"sep_rev_{as_of_year}")


# Cancellation of a scheduled meeting -> day it became public (decision Q20a of 2026-12-02). The meeting of
# 17-18 March 2020 was replaced by the meeting of Sunday 15 March 2020 (Powell press conference, 15.03.2020,
# transcript pp. 5 and 14): it counts at the closes up to Friday 13 March, no longer from the close of 16 March.
CANCELLATION_PUBLIC = {pd.Timestamp("2020-03-18"): pd.Timestamp("2020-03-15")}
# SEP publication -> day it was first announced, when that is later than 5 trading days before it (Codex review of
# 5.12, B2). The first SEP, published with the minutes on 20.11.2007, was announced by the Fed press release of
# 14.11.2007 at 9:10 a.m. (federalreserve.gov/newsevents/pressreleases/monetary20071114a.htm): it counts at the
# closes from 14 November on, not at the close of 13 November. The same release announced the 2008 SEP schedule
# (minutes of the January, April, June and October meetings).
ANNOUNCEMENT_PUBLIC = {pd.Timestamp("2007-11-20"): pd.Timestamp("2007-11-14")}


def _next_h(dates, events, h: int, withdrawn: dict | None = None, announced: dict | None = None) -> pd.Series:
    """0/1 at origin t (close of t): an event, as publicly known at the close of t, falls on one of the
    trading days t+1, ..., t+h. withdrawn: {event: day its cancellation became public}; such an event counts
    only at closes strictly before that day. announced: {event: day it was first announced (before the close)};
    such an event counts only at closes on or after that day."""
    dates = pd.DatetimeIndex(dates)
    ev = pd.DatetimeIndex([e for e in events if dates[0] <= e <= dates[-1]])
    assert ev.isin(dates).all(), "an event date is not a trading day"
    x = np.zeros(len(dates), dtype=np.int8)
    for e, p in zip(ev, dates.get_indexer(ev)):
        lo = max(p - h, 0)
        known = ((dates[lo:p] < (withdrawn or {}).get(e, pd.Timestamp.max))
                 & (dates[lo:p] >= (announced or {}).get(e, pd.Timestamp.min)))
        x[lo:p] = np.maximum(x[lo:p], known.astype(np.int8))
    return pd.Series(x, index=dates)


def _withdrawn(cal: pd.DataFrame) -> dict:
    cancelled = set(cal.loc[cal["cancelled"] == 1, "date"])
    assert cancelled == set(CANCELLATION_PUBLIC), "every cancelled meeting needs the day its cancellation became public"
    return CANCELLATION_PUBLIC


def load_calendar() -> pd.DataFrame:
    return pd.read_csv(RAW / "fomc_calendar.csv", parse_dates=["date", "start_date", "minutes_release"])


def fomc_next_h(dates, h: int, cal: pd.DataFrame | None = None) -> pd.Series:
    cal = load_calendar() if cal is None else cal
    return _next_h(dates, cal.loc[cal["scheduled"] == 1, "date"], h, _withdrawn(cal)).rename(f"fomc_next_{h}")


def sep_publication_dates(cal: pd.DataFrame) -> pd.Series:
    """SEP day for sep_next_h: minutes release before 2011-04-27, meeting day afterwards.

    Includes the SEP announced for the cancelled meeting of 18 March 2020 (no publication, no revision); it
    counts only at closes before its cancellation became public (Q20a of 2026-12-02, replaces Q8b)."""
    s = cal[(cal["sep"] == 1) & (cal["scheduled"] == 1)]
    return s["minutes_release"].where(s["date"] < SEP_ON_MEETING_DAY, s["date"])


def sep_next_h(dates, h: int, cal: pd.DataFrame | None = None) -> pd.Series:
    cal = load_calendar() if cal is None else cal
    pub = sep_publication_dates(cal)
    assert pub.min() >= FIRST_SEP
    assert set(ANNOUNCEMENT_PUBLIC) <= set(pub), "an announcement date must belong to a SEP publication"
    return _next_h(dates, pub, h, _withdrawn(cal), ANNOUNCEMENT_PUBLIC).rename(f"sep_next_{h}")


def sep_rev_lstm(dates, last_origin, revs: dict | None = None) -> pd.Series:
    """sep_rev of one LSTM fold (Q18a of 2026-12-02): the four std of the raw revisions use the publications
    available at the latest at the close of the last origin used for the weights (publication at 2 p.m.,
    so a SEP published that day is included), frozen for validation and test."""
    last = pd.Timestamp(last_origin)
    return sep_rev(dates, last.year + 1, revs, before=last + pd.Timedelta(days=1)).rename("sep_rev")

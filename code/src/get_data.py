"""Download functions for the raw data snapshot (not run by default).

Adapted from drafts written with Claude (Anthropic) on 2026-11-03 (see notes/ai_log.md);
rewritten into a module by Claude Code on 2026-11-30 at Dylan Zermatten's request.
The FRED key is read only from the environment variable FRED_API_KEY.
"""
import io
import os
import time
import pandas as pd

from .config import N_STOCKS, RAW

START, END = "2002-01-01", "2026-11-03"   # END exclusive: the snapshot ends on 2026-11-02
MIN_COVERAGE = 0.99       # share of market days a stock must have
BATCH_SIZE, PAUSE_SECONDS = 50, 2
MEMBERS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
SEP_IDS = {"unemp": "UNRATECTM", "pce": "PCECTPICTM", "core_pce": "JCXFECTM",
           "gdp": "GDPC1CTM", "ffr": "FEDTARCTM"}  # midpoint of the central tendency


def get_members() -> pd.DataFrame:
    """Current S&P 500 members from Wikipedia; Yahoo writes BRK.B as BRK-B."""
    import requests
    r = requests.get(MEMBERS_URL, headers={"User-Agent": "ADA-course-project"}, timeout=30)
    r.raise_for_status()
    table = pd.read_html(io.StringIO(r.text), attrs={"id": "constituents"})[0]
    members = table[["Symbol", "Security", "GICS Sector"]].copy()
    members.columns = ["ticker", "name", "sector"]
    members["ticker"] = members["ticker"].str.replace(".", "-", regex=False)
    return members.drop_duplicates("ticker").reset_index(drop=True)


def download_prices(tickers: list[str]) -> pd.DataFrame:
    """Download OHLCV in batches; one row per ticker and day."""
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        raw = yf.download(batch, start=START, end=END, auto_adjust=False,
                          group_by="ticker", progress=False, threads=True)
        for t in batch:
            if t in raw.columns.get_level_values(0):
                one = raw[t].reindex(columns=COLUMNS).dropna(how="all")
                if not one.empty:
                    frames.append(one.rename_axis("date").reset_index().assign(ticker=t))
        time.sleep(PAUSE_SECONDS)
    assert frames, "Yahoo returned no data."
    prices = pd.concat(frames, ignore_index=True)
    prices.columns = [c.lower().replace(" ", "_") for c in prices.columns]
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    """Count data problems per ticker; nothing is deleted here."""
    ohlc = prices[["open", "high", "low", "close"]]
    p = prices.assign(
        bad_price=ohlc.le(0).any(axis=1),
        bad_range=(prices["high"] < prices[["open", "close", "low"]].max(axis=1))
        | (prices["low"] > prices[["open", "close", "high"]].min(axis=1)),
        zero_range=prices["high"] == prices["low"],
        zero_volume=prices["volume"].fillna(0) == 0,
        missing_ohlc=ohlc.isna().any(axis=1))
    report = p.groupby("ticker").agg(
        first_date=("date", "min"), last_date=("date", "max"), days=("date", "size"),
        duplicate_days=("date", lambda s: int(s.duplicated().sum())),
        missing_ohlc=("missing_ohlc", "sum"), bad_price=("bad_price", "sum"),
        bad_range=("bad_range", "sum"), zero_range=("zero_range", "sum"),
        zero_volume=("zero_volume", "sum"))
    report["coverage"] = report["days"] / prices["date"].nunique()
    return report.reset_index()


def select_universe(prices, report, members, n=N_STOCKS, min_coverage=MIN_COVERAGE):
    """Full-history stocks, then the n with the highest median dollar volume in year one."""
    first_day = prices["date"].min()        # first market day (2002-01-02 in the snapshot)
    ok = report[(report["first_date"] == first_day) & (report["coverage"] >= min_coverage)]
    y1 = prices[prices["ticker"].isin(ok["ticker"]) & (prices["date"].dt.year == first_day.year)]
    dv = ((y1["close"] * y1["volume"]).groupby(y1["ticker"]).median()
          .sort_values(ascending=False).rename("median_dollar_volume_first_year"))
    return dv.head(n).reset_index().merge(members, on="ticker", how="left")


def download_sep_vintages() -> None:
    """All ALFRED vintages of the SEP series, written to RAW/sep_<name>.csv."""
    from fredapi import Fred
    fred = Fred(api_key=os.environ["FRED_API_KEY"])  # KeyError if the key is not set
    for name, sid in SEP_IDS.items():
        fred.get_series_all_releases(sid).to_csv(RAW / f"sep_{name}.csv", index=False)


def download_all() -> None:
    """Rebuild every raw file of the snapshot (results will differ from the frozen one)."""
    (members := get_members()).to_csv(RAW / "sp500_members.csv", index=False)
    (prices := download_prices(members["ticker"].tolist())).to_csv(RAW / "prices_all.csv.gz", index=False)
    (report := quality_report(prices)).to_csv(RAW / "data_quality.csv", index=False)
    select_universe(prices, report, members).to_csv(RAW / "universe.csv", index=False)
    download_sep_vintages()
    build_fomc_calendar().to_csv(RAW / "fomc_calendar.csv", index=False)


# --- FOMC calendar (added 2026-12-01 by Claude Code at Dylan Zermatten's request) ---------
FED = "https://www.federalreserve.gov/monetarypolicy/"
MONTHS = {m[:3]: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"], start=1)}


def page_lines(url: str) -> list[str]:
    """Visible text of a Fed page, one non-empty line per HTML text node."""
    import html, re, requests
    r = requests.get(url, headers={"User-Agent": "ADA-course-project"}, timeout=60)
    r.raise_for_status()
    s = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S)
    s = html.unescape(re.sub(r"<[^>]+>", "\n", s))
    return [" ".join(x.split()) for x in s.split("\n") if x.strip()]


def meeting_dates(when: str, year: int) -> tuple:
    """'January 29-30', 'July 31-August 1', 'Apr/May 30-1', 'March 19' -> (start, end)."""
    import re
    w = re.sub(r"\(.*?\)|\*|Meeting|Conference Call", "", when).strip()
    if m := re.fullmatch(r"(\w+)/(\w+) (\d+)-(\d+)", w):
        m1, m2, d1, d2 = m.groups()
    elif m := re.fullmatch(r"(\w+) (\d+)-(\w+) (\d+)", w):
        m1, d1, m2, d2 = m.groups()
    elif m := re.fullmatch(r"(\w+) (\d+)-(\d+)", w):
        m1, d1, d2 = m.groups(); m2 = m1
    elif m := re.fullmatch(r"(\w+) (\d+)", w):
        m1, d1 = m.groups(); m2, d2 = m1, d1
    else:
        raise ValueError(f"cannot read meeting date {when!r}")
    f = lambda mo, d: pd.Timestamp(year, MONTHS[mo[:3]], int(d))  # noqa: E731
    return f(m1, d1), f(m2, d2)


ANNOUNCED_SEP = {pd.Timestamp("2020-03-18"):  # "March 17-18*" on the calendar published in advance
                 "https://web.archive.org/web/20200203230932/https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"}


def parse_blocks(heads: list, lines: list, year: int, url: str) -> list[dict]:
    """One row per meeting block; scheduled = regular meeting with a statement; sep from SEP links.

    A cancelled meeting (17-18 March 2020) stays as scheduled = 1, cancelled = 1: it was on the calendar
    published in advance; sep = 1 when that calendar announced a SEP (decisions of Dylan Q1b and Q8b,
    2026-12-01, analysis plan B2). The historical page shows no SEP marker for it, so the announced SEP
    comes from ANNOUNCED_SEP (calendar archived on 2020-02-03)."""
    import re
    rows = []
    for (k, when), nxt in zip(heads, [h[0] for h in heads[1:]] + [len(lines)]):
        block, low = lines[k + 1:nxt], when.lower()
        cancelled = "cancelled" in low                  # on the published calendar, but not held
        start, end = meeting_dates(when, year)
        regular = not any(w in low for w in ("unscheduled", "notation", "conference call"))
        rel = [re.search(r"Released ([A-Z][a-z]+)\.? (\d{1,2}), (\d{4})", x) for x in block]
        rel = next((pd.Timestamp(int(m[3]), MONTHS[m[1][:3]], int(m[2])) for m in rel if m), pd.NaT)
        rows.append({"date": end, "start_date": start,
                     "scheduled": int(cancelled or (regular and any(x.startswith("Statement") for x in block))),
                     "sep": int(when.endswith("*") or any("SEP" in x or "Projection" in x for x in block)
                                or (cancelled and end in ANNOUNCED_SEP)),
                     "minutes_release": rel, "cancelled": int(cancelled), "source_url": url})
    return rows


def build_fomc_calendar(first: int = 2002, last: int = 2026) -> pd.DataFrame:
    """FOMC meetings from the Fed website: yearly historical pages, then the current calendar page."""
    import re
    rows = []
    for y in range(first, 2021):
        url = f"{FED}fomchistorical{y}.htm"
        L = page_lines(url)
        heads = [(k, x[: -len(f" - {y}")]) for k, x in enumerate(L)
                 if x.endswith(f" - {y}") and not x.startswith("The Fed")]
        rows += parse_blocks(heads, L, y, url)
        time.sleep(1)
    url = f"{FED}fomccalendars.htm"
    L, heads, year = page_lines(url), {}, None
    mon = r"(January|February|March|April|May|June|July|August|September|October|November|December|[A-Z][a-z]{2}/[A-Z][a-z]{2})"
    for k, x in enumerate(L):
        if m := re.fullmatch(r"(\d{4}) FOMC Meetings", x):
            year = int(m[1]); heads.setdefault(year, []); continue
        if year and 2021 <= year <= last and re.fullmatch(mon, x):
            heads[year].append((k, f"{x} {L[k + 1]}"))
    for y, h in heads.items():
        if 2021 <= y <= last:
            h = [(k + 1, w) for k, w in h]               # block starts after the day line
            rows += parse_blocks(h, L, y, url)
    cal = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    cal = cal[(cal["date"].dt.year >= first) & (cal["date"].dt.year <= last)]
    assert not cal["date"].duplicated().any()
    return cal[["date", "start_date", "scheduled", "sep", "minutes_release", "cancelled", "source_url"]]

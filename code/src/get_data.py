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

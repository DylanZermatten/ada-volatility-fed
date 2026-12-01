# Data sources and terms of use

The files in `data/raw/` are a frozen snapshot. They are not downloaded again when the code runs, because Yahoo Finance prices and the Wikipedia list of S&P 500 members change over time.
This file states where each file comes from and which terms apply. It does not restate those terms: follow the links.

## 1. Stock prices: Yahoo Finance, downloaded with yfinance

- Source: Yahoo Finance, downloaded with the Python package [yfinance](https://github.com/ranaroussi/yfinance) 0.2.50 (Apache-2.0 licence). yfinance is an open-source project that is not affiliated with, endorsed by or vetted by Yahoo.
- Terms of use of Yahoo: https://legal.yahoo.com/xw/en/yahoo/terms/otos/index.html
- The raw prices are redistributed here for reproducibility of this course project only; users are responsible for complying with Yahoo's terms.

## 2. SEP projection vintages: FRED / ALFRED, Federal Reserve Bank of St. Louis

- Source: FRED and ALFRED, Federal Reserve Bank of St. Louis, all vintages downloaded with the Python package fredapi.
- Series (midpoint of the central tendency of the FOMC Summary of Economic Projections): `UNRATECTM` (unemployment rate), `GDPC1CTM` (real GDP growth), `PCECTPICTM` (PCE inflation), `JCXFECTM` (core PCE inflation), `FEDTARCTM` (federal funds rate).
- Terms of use: https://fred.stlouisfed.org/legal/

## 3. Federal Reserve Board

- Source: Board of Governors of the Federal Reserve System, https://www.federalreserve.gov
- `sep_manual_2015-12-16.csv`: values typed by hand from the projection tables of 16 December 2015 (the URL of each value is in the `source` column).
- `fomc_calendar.csv`: FOMC meetings 2002–2026 read on 2026-12-01 from https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm (2021–2026) and the yearly pages linked from https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm (2002–2020); the page of each meeting is in the `source_url` column. The meeting of 17-18 March 2020, cancelled but on the calendar published in advance, is kept with `cancelled = 1` and `sep = 1` (SEP announced by that calendar) (calendar archived on 2020-02-03: https://web.archive.org/web/20200203230932/https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
- Disclaimer and terms: https://www.federalreserve.gov/disclaimer.htm

## 4. List of S&P 500 members: Wikipedia

- Source: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies (table `constituents`: ticker, name, GICS sector).
- Licence: Creative Commons Attribution-ShareAlike 4.0, https://creativecommons.org/licenses/by-sa/4.0/
- `sp500_members.csv` is distributed under the same licence.

## 5. Files in `data/raw/`

| File | Source | Snapshot | SHA-256 |
|---|---|---|---|
| `prices_all.csv.gz` | Yahoo Finance (1) | prices from 2002-01-02 to 2026-11-02, downloaded on 2026-11-09 | `63fd2b1d7b01a90b9b669d284ff9790a331083ad4683b598b0a230cc15eeca7e` |
| `universe.csv` | derived from (1) and (4) | 2026-11-09 | `f5c8f27b5b3df0cefdd95523c1276aefc1b55a251f3376cf36abe608d71b8443` |
| `data_quality.csv` | derived from (1) | 2026-11-09 | `9431d31f350499f303348860a475a706663b77ea447564b971b5b7caef97f108` |
| `sp500_members.csv` | Wikipedia (4) | 2026-11-09 | `afd56a202c875eead7bdbb2327c1e8a4d8ac4b2b70f7f1ead7c49559d5289d2a` |
| `sep_unemp.csv` | FRED/ALFRED `UNRATECTM` (2) | 2026-11-03 | `42bb8443d31463f65f0ba6853b4dbed61922e128d187f303119482f080f357c0` |
| `sep_gdp.csv` | FRED/ALFRED `GDPC1CTM` (2) | 2026-11-03 | `7f4cccd1471fd0222b09e44268861c34525c41782d253bd6ae0bd862cecaccc8` |
| `sep_pce.csv` | FRED/ALFRED `PCECTPICTM` (2) | 2026-11-03 | `e79e20c0f3d775c38f1f54828bdcfa2f0c770ca76a67c8f7c90bfe28e3006139` |
| `sep_core_pce.csv` | FRED/ALFRED `JCXFECTM` (2) | 2026-11-03 | `a42742715a8cfcfd392dd2df0e894ab8138460d8c217dca61dc193d3cd0d44fe` |
| `sep_ffr.csv` | FRED/ALFRED `FEDTARCTM` (2) | 2026-11-03 | `5b5e3ec9cb0ec6f8120687ebe6b2c7f2fc4455dcb286e3a246b1ba8214a2dd77` |
| `sep_manual_2015-12-16.csv` | Federal Reserve Board (3) | 2026-11-03 | `8e24b921af4011d0bd9328b8fc4b29947517554418170a87d5ff9a5939e193d2` |
| `fomc_calendar.csv` | Federal Reserve Board (3) | built on 2026-12-01 | `52bedf2ac42136125b504ecb9309bb454f5b6f29b4342d107e6cfbf6c5c41faa` |

The code checks every SHA-256 value above before using the data (`check_snapshot()` in `code/src/config.py`).

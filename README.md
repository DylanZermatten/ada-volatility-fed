# ada-volatility-fed

## What it does

This project compares a pooled LSTM with HAR models for forecasting the daily Garman-Klass volatility of 100 large S&P 500 stocks, one and five trading days ahead.
It also tests whether the FOMC meeting calendar and the size of the Fed's Summary of Economic Projections (SEP) revisions add forecasting power.

Universe: the 100 stocks with the highest median dollar volume in 2002 among the **S&P 500 constituents of November 2026 with a full price history since 2 January 2002**.
Eligibility uses survival up to 2026 (survivorship bias): the results are a historical comparison conditional on this universe, not a real-time one.

Periods: forecast origins of the test run from 2 January 2008 to 30 October 2026 (h = 1) or 26 October 2026 (h = 5); the last target ends on 2 November 2026.
"Validation 2007" means the last 252 common origins before the test year, whose targets end in 2007 (origins 28.12.2006 to 28.12.2007 at h = 1, 21.12.2006 to 21.12.2007 at h = 5).

## Machine

All results were produced on a MacBook Pro (Intel x86_64), macOS 15.8.3, Python 3.12.16, CPU only, 1 PyTorch thread.
Reproduction was tested in the course Nuvolos workspace (1 vCPU, 4 GB): to be completed.

## Install

```bash
python3.12 -m venv ~/venvs/ada
source ~/venvs/ada/bin/activate
pip install -r requirements.txt
```

On Linux (e.g. Nuvolos), install the CPU build of PyTorch first: `pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu`

## Run

All commands start in the root of a fresh clone, `ada-volatility-fed/`, with the virtual environment of the section Install active.
`code/01_get_data.ipynb` documents the download; it is not run, because the raw data are versioned in `data/raw/` (SHA-256 checked by `check_snapshot()`).

### Fast path (no LSTM training)

The LSTM forecasts are not in Git (about 650 MB). They are provided as an archive with the submission: to be completed (file name and SHA-256).

```bash
tar -xzf <archive>.tar.gz          # restores outputs/forecasts/ and outputs/robustness/
jupyter nbconvert --to notebook --execute --inplace code/02_clean_merge.ipynb   # panel (data/processed/)
jupyter nbconvert --to notebook --execute --inplace code/04_har.ipynb           # HAR (minutes)
jupyter nbconvert --to notebook --execute --inplace code/06_evaluation.ipynb    # LSTM evaluation, T1-T4, Holm
jupyter nbconvert --to notebook --execute --inplace code/08_announcements_crises_errors.ipynb
jupyter nbconvert --to notebook --execute --inplace code/09_robustness.ipynb    # R1-R5, Table 5
```

The evaluation reads every saved file and refuses a file whose protocol, code identity or data identity differs from the current ones.

### Full path (retrains everything)

1. Panel and HAR: `02_clean_merge` and `04_har`, as above.
2. LSTM: tuning on a panel cut at 31.12.2007 (validation 2007 only), written to `tables/lstm_tuning.csv`, then the 360 grid tasks
(base and calendar 2008-2026, calendar08 and calendar_sep 2016-2026; h = 1 and 5; seeds 42, 43, 44) with the configuration retained for each horizon.
Detached, 3 processes with 1 PyTorch thread each; on the Mac kept awake with `caffeinate -is` (drop it on Linux):

```bash
mkdir -p outputs/logs && (cd code && nohup caffeinate -is python -m src.launch_lstm --procs 3 > ../outputs/logs/lstm_launch.log 2>&1 &)
```

Running the same command again resumes: a saved task is reused only if its protocol, code, data, task parameters, keys and targets match;
a lock per task makes a second launcher wait for the first one's output and check it.
A reduced end-to-end check (`--smoke-tickers`, `--years-limit`, `--max-epochs`) must be given its own `--out` and `--tables` folders.

3. Evaluation and analyses: `06_evaluation`, then `05_lstm_walkforward` (demonstrations; it reads the task inventory written by 06), then `08_announcements_crises_errors`, then `10_signed_revisions` (signed SEP revisions per series, exploratory; HAR only, after `04_har`).
4. Robustness LSTM (684 tasks: R1 Parkinson, R2 rolling window, R3 drawn stocks, R4 windows of 10 and 44 days, R5 whole purged sample), after step 2 (R5 reuses the best epochs of the main grid):

```bash
(cd code && nohup caffeinate -is python -m src.robust_lstm --procs 3 > ../outputs/logs/robustness.log 2>&1 &)
```

then `09_robustness` (Table 5).

### Tests

`python -m pytest code/tests -q`. Most tests use only `data/raw/` and small synthetic panels; the tests marked `needs_panel` read `data/processed/panel_gk.pkl`
(run `02_clean_merge` first, skipped otherwise), a few read tables of `tables/`, and some train a very small network for a few seconds.

## Running time

| Step | Mac | Nuvolos |
|---|---|---|
| `02_clean_merge` | 14 s | to be measured |
| `04_har` | 3 min 38 s | to be measured |
| LSTM tuning and grid (`src.launch_lstm`) | to be completed after the run of December 2026 | not run |
| `05_lstm_walkforward` | 3 min 3 s | to be measured |
| `06_evaluation` | to be measured | to be measured |
| `08_announcements_crises_errors` | to be measured | to be measured |
| Robustness LSTM (`src.robust_lstm`) | 6 h 27 min (run of 5.12.2026) | not run |
| `09_robustness` | to be measured | to be measured |
| `10_signed_revisions` | 1 min 10 s (6.12.2026) | to be measured |

`tables/lstm_compute_time.csv` records the measured time of each LSTM run. `tables/lstm_time_projection.csv` is the projection of 1.12.2026 (analysis plan, item 11), made before the first run; its script is not kept.

## Data

Stock prices come from Yahoo Finance via yfinance; SEP projections come from FRED/ALFRED (Federal Reserve Bank of St. Louis); the FOMC meeting calendar is built from the Federal Reserve Board website. See `LICENSE_DATA.md` for sources and terms of use.

## Requirements covered

- 4.24: running time and machine (sections Machine and Running time).
- 4.25: code, saved forecasts (archive provided with the submission, see Fast path), and a statement of the machine used.

## Reference tables

T1-T4 with Holm: `tables/dm_main_t1_t4.csv` (final reference). `tables/dm_har.csv` holds the HAR-only tests and the exploratory HAR comparisons.
Every CSV written by the code starts with `#` lines giving its creation time and working commit; "uncommitted changes" means the tree was not clean at that time.

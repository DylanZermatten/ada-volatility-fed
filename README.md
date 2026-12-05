# ada-volatility-fed

## What it does

This project compares a pooled LSTM with HAR models for forecasting the daily Garman-Klass volatility of 100 large S&P 500 stocks, one and five trading days ahead.
It also tests whether the FOMC meeting calendar and the size of the Fed's Summary of Economic Projections (SEP) revisions add forecasting power.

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

- **Fast path (no retraining):** run `code/07_figures_tables.ipynb`. It reads the saved forecasts in `outputs/forecasts/` and regenerates every table and figure.
- **Full path:** run `code/01_get_data.ipynb` to `code/07_figures_tables.ipynb` in order. This retrains all models.

### Full path, step by step (from the repository root)

All commands start in the root of a fresh clone, `ada-volatility-fed/`, with the virtual environment of the section Install active.

1. Data (versioned in `data/raw/`, never downloaded again) and derived panel, then HAR:

```bash
jupyter nbconvert --to notebook --execute --inplace code/02_clean_merge.ipynb
jupyter nbconvert --to notebook --execute --inplace code/04_har.ipynb
```

2. LSTM training: tuning on a panel cut at 31.12.2007 (validation 2007 only), written to `tables/lstm_tuning.csv`, then the 360 grid tasks
(base and calendar 2008-2026, calendar08 and calendar_sep 2016-2026; h = 1 and 5; seeds 42, 43, 44) with the configuration retained for each horizon.
Detached, 3 processes with 1 PyTorch thread each; on the Mac kept awake with `caffeinate -is` (drop it on Linux):

```bash
mkdir -p outputs/logs && (cd code && nohup caffeinate -is python -m src.launch_lstm --procs 3 > ../outputs/logs/lstm_launch.log 2>&1 &)
```

Running the same command again resumes: a saved task is reused only if its protocol, code, data, task parameters, keys and targets match;
a lock per task makes a second launcher wait for the first one's output and check it.
A reduced end-to-end check (`--smoke-tickers`, `--years-limit`, `--max-epochs`) must be given its own `--out` and `--tables` folders.

3. Evaluation (mean of the 3 seeds, alignment with HAR*, losses, Diebold-Mariano tests T1-T4 with Holm per loss family):

```bash
jupyter nbconvert --to notebook --execute --inplace code/06_evaluation.ipynb
```

(the notebook calls `python -m src.lstm_eval`, which can also be run from `code/`).

4. Tests: `python -m pytest code/tests -q` (they read only the versioned files of `data/raw/`).

## Running time

| Notebook | Mac | Nuvolos |
|---|---|---|
| `01_get_data` | 13 s | to be measured |
| `02_clean_merge` | 14 s | to be measured |
| `03_features_eda` | to be measured | to be measured |
| `04_har` | 3 min 38 s | to be measured |
| `05_lstm_walkforward` | 3 min 3 s (first window only) | to be measured |
| `06_evaluation` | to be measured | to be measured |
| `07_figures_tables` | to be measured | to be measured |

## Data

Stock prices come from Yahoo Finance via yfinance; SEP projections come from FRED/ALFRED (Federal Reserve Bank of St. Louis); the FOMC meeting calendar is built from the Federal Reserve Board website. See `LICENSE_DATA.md` for sources and terms of use.

## Requirements covered

- 4.24: running time and machine (sections Machine and Running time).
- 4.25: code, saved output in `outputs/forecasts/`, and a statement of the machine used.

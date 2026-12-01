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

## Running time

| Notebook | Mac | Nuvolos |
|---|---|---|
| `01_get_data` | 11 s | to be measured |
| `02_clean_merge` | 15 s | to be measured |
| `03_features_eda` | to be measured | to be measured |
| `04_har` | to be measured | to be measured |
| `05_lstm_walkforward` | 3 min 3 s (first window only) | to be measured |
| `06_evaluation` | to be measured | to be measured |
| `07_figures_tables` | to be measured | to be measured |

## Data

Stock prices come from Yahoo Finance via yfinance; SEP projections come from FRED/ALFRED (Federal Reserve Bank of St. Louis); the FOMC meeting calendar is built from the Federal Reserve Board website. See `LICENSE_DATA.md` for sources and terms of use.

## Requirements covered

- 4.24: running time and machine (sections Machine and Running time).
- 4.25: code, saved output in `outputs/forecasts/`, and a statement of the machine used.

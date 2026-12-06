"""Single source of paths, dates, seeds and fixed settings.

Origin: written by Claude Code (Anthropic) at Dylan Zermatten's request,
"create config.py with relative paths, frozen dates and seeds" (2026-11-30),
reviewed by Dylan. Values come from references/plan.md and CLAUDE.md section 5.
"""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np

# --- Paths: relative to the repository root, identical on the Mac and on Nuvolos.
ROOT = Path(__file__).resolve().parents[2]          # code/src/config.py -> repo root
DATA = Path(os.environ.get("ADA_DATA", ROOT / "data"))  # override with ADA_DATA
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FORECASTS = ROOT / "outputs" / "forecasts"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
for _d in (PROCESSED, FORECASTS, FIGURES, TABLES, ROOT / "outputs" / "logs"):   # fresh clone: output folders
    _d.mkdir(parents=True, exist_ok=True)

# --- Reference data snapshot (notes/data-snapshot-2026-11-30.md).
SNAPSHOT_SHA256 = {
    "prices_all.csv.gz": "63fd2b1d7b01a90b9b669d284ff9790a331083ad4683b598b0a230cc15eeca7e",
    "universe.csv": "f5c8f27b5b3df0cefdd95523c1276aefc1b55a251f3376cf36abe608d71b8443",
    "data_quality.csv": "9431d31f350499f303348860a475a706663b77ea447564b971b5b7caef97f108",
    "sp500_members.csv": "afd56a202c875eead7bdbb2327c1e8a4d8ac4b2b70f7f1ead7c49559d5289d2a",
    "sep_unemp.csv": "42bb8443d31463f65f0ba6853b4dbed61922e128d187f303119482f080f357c0",
    "sep_gdp.csv": "7f4cccd1471fd0222b09e44268861c34525c41782d253bd6ae0bd862cecaccc8",
    "sep_pce.csv": "e79e20c0f3d775c38f1f54828bdcfa2f0c770ca76a67c8f7c90bfe28e3006139",
    "sep_core_pce.csv": "a42742715a8cfcfd392dd2df0e894ab8138460d8c217dca61dc193d3cd0d44fe",
    "sep_ffr.csv": "5b5e3ec9cb0ec6f8120687ebe6b2c7f2fc4455dcb286e3a246b1ba8214a2dd77",
    "sep_manual_2015-12-16.csv": "8e24b921af4011d0bd9328b8fc4b29947517554418170a87d5ff9a5939e193d2",
    "fomc_calendar.csv": "52bedf2ac42136125b504ecb9309bb454f5b6f29b4342d107e6cfbf6c5c41faa",  # built 2026-12-01 from federalreserve.gov
}

# --- Sample and calendar.
FIRST_DATE = "2002-01-02"
LAST_DATE = "2026-11-02"
N_STOCKS = 100
TEST_START = "2008-01-01"        # walk-forward test of base and calendar models
VALIDATION_YEAR = 2007           # HAR* choice and LSTM tuning
REV_TRAIN_START = "2008-02-20"   # first computable SEP revision
REV_TEST_START = "2016-01-01"    # revision test window

# --- Target and features.
HORIZONS = (1, 5)
VAR_FLOOR = 1e-8                 # Garman-Klass variance floor, applied before any mean
HAR_LAGS = (1, 5, 22)
SEP_SIGNAL_DAYS = 5              # closes starting at the release-day close

# --- LSTM (starting architecture and early stopping).
LSTM_WINDOW = 22
LSTM_HIDDEN = 32
BATCH_SIZE = 1024
MAX_EPOCHS = 10
PATIENCE = 2
VAL_DATES = 252                  # last common dates of the purged sample

# --- Seeds.
SEED = 42
LSTM_SEEDS = (SEED, SEED + 1, SEED + 2)
DRAW_SEED = SEED                 # robustness R3: draw of 100 stocks among the 367 (P-029)


def set_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy and (if installed) PyTorch seeds; one CPU thread."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_snapshot(folder: Path = RAW) -> None:
    """Stop if a data file differs from the reference snapshot."""
    for name, expected in SNAPSHOT_SHA256.items():
        got = sha256(folder / name)
        assert got == expected, f"{name}: {got} != reference {expected}"

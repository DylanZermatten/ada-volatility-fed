"""P-023: HAR is estimated on exactly the period of the LSTM weights (references/plan.md, Protocole principal).
Checked on the real panel: same number of rows and same first and last origin, for h = 1 and 5 and three test
years (both take the train mask of splits.window_split).

Origin: written by Claude Code (Anthropic) on 2026-12-06 at Dylan Zermatten's request ("fill the code gaps before the
paper: P-023 assert on the dates of the two samples"). Run: pytest code/tests -q
"""
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED  # noqa: E402
from src.har import BASE, walk_forward  # noqa: E402
from src.run_parallel import training_mask  # noqa: E402
from src.splits import window_split  # noqa: E402

needs_panel = pytest.mark.skipif(not (PROCESSED / "panel_gk.pkl").exists(), reason="needs data/processed/panel_gk.pkl")


@pytest.fixture(scope="module")
def panel():
    return pd.read_pickle(PROCESSED / "panel_gk.pkl")


@needs_panel
@pytest.mark.parametrize("h", [1, 5])
def test_har_and_lstm_weights_share_the_estimation_period(panel, h):
    years = (2008, 2017, 2026)
    _, log = walk_forward(panel, h, "per_stock", BASE, years)
    for row in log.itertuples():
        lstm = training_mask(panel, window_split(panel, h, row.year), "base")      # rows of the LSTM weights
        d = panel.loc[lstm, "date"]
        assert (row.n_train, row.train_first, row.train_last) == (int(lstm.sum()), d.min(), d.max()), row.year

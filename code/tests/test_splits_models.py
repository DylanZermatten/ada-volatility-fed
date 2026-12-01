"""Tests of code/src/splits.py and code/src/models.py (run: pytest code/tests -q).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("tests: normalisation without validation dates, purge of h days, batch shapes"), reviewed by Dylan.
Synthetic panel: 3 tickers, business days 2005-01-03 to 2008-12-31.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import WindowDataset, loader  # noqa: E402
from src.splits import norm_stats, window_split  # noqa: E402
from src.volatility import har_features, targets  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    dates = pd.bdate_range("2005-01-03", "2008-12-31")
    rng = np.random.default_rng(0)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates,
                                 "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("AAA", "BBB", "CCC")], ignore_index=True)
    return p.join(targets(p)).join(har_features(p))


@pytest.mark.parametrize("h", [1, 5])
def test_training_ends_h_days_before_validation(panel, h):
    s = window_split(panel, h, 2008)
    for _, g in panel.groupby("ticker"):
        pos = np.arange(len(g))
        last_train = pos[s["train"][g.index].to_numpy()].max()
        first_val = pos[s["val"][g.index].to_numpy()].min()
        assert first_val - last_train >= h          # target of the last train origin ends before validation
    assert panel.loc[s["val"], "date"].nunique() == 252


@pytest.mark.parametrize("h", [1, 5])
def test_normalisation_uses_no_validation_date(panel, h):
    s = window_split(panel, h, 2008)
    stats = norm_stats(panel, s["train"])
    assert (stats["last_train"] < s["val_start"]).all()
    changed = panel.copy()
    changed.loc[changed["date"] >= s["val_start"], "gk"] *= 1000   # alter validation and test
    pd.testing.assert_frame_equal(stats, norm_stats(changed, s["train"]))


def test_batch_shapes(panel):
    s = window_split(panel, 1, 2008)
    rows = np.flatnonzero(s["train"].to_numpy())
    ds = WindowDataset(panel, rows, 1, norm_stats(panel, s["train"]))
    x, y = next(iter(loader(ds, shuffle=True, seed=0, batch=64)))
    assert x.shape == (64, 22, 1) and y.shape == (64,) and str(x.dtype) == "torch.float32"
    r = rows[0]                                       # first window = ln v from r-21 to r
    mu, sd = ds.mu[r], ds.sd[r]
    expected = (np.log(panel["gk"].to_numpy()[r - 21:r + 1]) - mu) / sd
    np.testing.assert_allclose(ds[[0]][0].numpy().ravel(), expected, rtol=1e-5, atol=1e-5)

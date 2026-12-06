"""Tests of the signed SEP revisions per series (docs/plan-change-2026-12-06-signed-revisions.md, P-018).

Origin: written by Claude Code (Anthropic) on 2026-12-06 at Dylan Zermatten's request ("signed SEP revisions
per series, one model per series"): scaling consistent with R_k, a hand case, 5-close signal, nothing before
the first revision.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src import signed_revisions as sr  # noqa: E402
from src.config import PROCESSED, SEP_SIGNAL_DAYS  # noqa: E402

GRID = ff.sep_grid()
REVS = ff.revisions(GRID)
DATES = pd.read_pickle(PROCESSED / "sep_rev.pkl").index     # trading dates of the panel


@pytest.mark.parametrize("year", [2016, 2020, 2026])
def test_abs_mean_over_series_gives_R(year, monkeypatch):
    """(a) Same scaling as R_k: with |.| instead of the sign, the mean over the 4 series is R_k.
    sigma_s stays the std of the raw (signed) revisions, as in R_k."""
    sd = ff.train_sd(REVS, year)
    monkeypatch.setattr(ff, "train_sd", lambda revs, as_of_year, *a, **k: sd)
    abs_revs = {s: r.abs() for s, r in REVS.items()}
    mean_abs = pd.concat([sr.signed_index(s, year, abs_revs) for s in ff.SERIES], axis=1).mean(axis=1)
    R = ff.revision_index(year, REVS)
    pd.testing.assert_index_equal(mean_abs.index, R.index)
    np.testing.assert_allclose(mean_abs.to_numpy(), R.to_numpy(), rtol=1e-12)


def test_hand_case_unemp_june_2020():
    """(b) r_unemp for the SEP of 2020-06-10 (as_of_year 2020), computed directly from the grid."""
    k = pd.Timestamp("2020-06-10")
    g = GRID["unemp"]
    prev = g.index[g.index.get_loc(k) - 1]
    d = (g.loc[k] - g.loc[prev]).dropna()                     # years present at k and k-1
    raw = (g - g.shift(1)).to_numpy()[g.index < pd.Timestamp("2020-01-01")]
    sd = np.std(raw[~np.isnan(raw)], ddof=1)
    expected = (d / sd).mean()
    assert sr.signed_index("unemp", 2020, REVS)[k] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("series", ff.SERIES)
def test_signal_on_five_closes(series):
    """(c) x = r on exactly the 5 closes from the publication-day close, 0 elsewhere."""
    r = sr.signed_index(series, 2020, REVS)
    x = sr.signed_signal(DATES, series, 2020, REVS)
    expected = np.zeros(len(DATES))
    for day, v in r.items():
        i = int(DATES.searchsorted(day))
        expected[i:i + SEP_SIGNAL_DAYS] = v
    np.testing.assert_array_equal(x.to_numpy(), expected)
    on = (x != 0)
    assert on.sum() == SEP_SIGNAL_DAYS * int((r != 0).sum())   # r = 0 when the projections are unchanged
    assert (~on | (ff.sep_rev(DATES, 2020, REVS) != 0)).all(), "only on the closes of sep_rev"


@pytest.mark.parametrize("series", ff.SERIES)
def test_nothing_before_first_revision(series):
    """(d) No non-zero value before the close of the second publication (the first one has no revision)."""
    second = REVS[series].index[1]
    x = sr.signal_table(DATES, series, REVS)
    assert list(x.columns) == [f"sep_rev_{y}" for y in sr.YEARS]
    assert (x[x.index < second] == 0).all().all()
    assert (x.loc[x.index >= second] != 0).any().all()

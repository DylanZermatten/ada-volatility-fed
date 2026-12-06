"""Signed SEP revisions, one series at a time (item 3 of the analysis plan, P-018).

Origin: written by Claude Code (Anthropic) on 2026-12-06 at Dylan Zermatten's request ("signed SEP revisions
per series, one model per series", decision of 6.12.2026, 11:53), reviewed by Dylan.
Rules: docs/plan-change-2026-12-06-signed-revisions.md. Reuses fed_features (grid, revisions, training std,
date rule) without changing it, so the code fingerprint of the LSTM forecasts is unchanged.
Units: r_{s,k} and x_{s,t} have no unit (multiples of the training std of the raw revisions of series s);
positive = projection raised. x_{s,t} is known at the close of the publication day (release at 2 p.m.).
"""
import numpy as np
import pandas as pd

from . import fed_features as ff
from .config import SEP_SIGNAL_DAYS

YEARS = range(2016, 2027)


def _common(revs: dict) -> np.ndarray:
    """Target years where every series has a revision (publication x year), as in fed_features.revision_index."""
    return np.logical_and.reduce([r.notna().to_numpy() for r in revs.values()])


def signed_index(series: str, as_of_year: int, revs: dict) -> pd.Series:
    """r_{s,k}: mean over the common target years of (projection_k - projection_{k-1}) / sigma_s, signed.

    sigma_s = fed_features.train_sd (publications before 1 January of as_of_year). The first publication,
    without a revision, is dropped."""
    sd = ff.train_sd(revs, as_of_year)[series]
    common = _common(revs)
    own = revs[series].notna().to_numpy()
    assert (own == common).all(), "target years of this series differ from the common years (note of 2026-12-06)"
    scaled = np.where(common, revs[series].to_numpy() / sd, 0.0)
    n = common.sum(axis=1).astype(float)
    out = pd.Series(scaled.sum(axis=1) / np.where(n > 0, n, np.nan), index=revs[series].index, name=series)
    assert out.isna().sum() == 1 and out.isna().iloc[0], "only the first publication may lack a revision"
    return out.dropna()


def signed_signal(dates, series: str, as_of_year: int, revs: dict) -> pd.Series:
    """x_{s,t} = r_{s,k} on the SEP_SIGNAL_DAYS closes from the close of publication day k; 0 elsewhere.
    Same date rule as fed_features.sep_rev (first trading day >= publication day, no overlap)."""
    dates, x = pd.DatetimeIndex(dates), np.zeros(len(dates))
    hit = np.zeros(len(dates), dtype=bool)
    for day, r in signed_index(series, as_of_year, revs).items():
        i = int(dates.searchsorted(day))
        if i < len(dates):
            assert not hit[i:i + SEP_SIGNAL_DAYS].any(), f"overlapping SEP signals at {day.date()}"
            x[i:i + SEP_SIGNAL_DAYS], hit[i:i + SEP_SIGNAL_DAYS] = r, True
    return pd.Series(x, index=dates, name=f"sep_rev_{as_of_year}")


def signal_table(dates, series: str, revs: dict | None = None, years=YEARS) -> pd.DataFrame:
    """Table date x 'sep_rev_<as_of_year>' for walk_forward(..., sep_rev=...): x_s is passed under the name
    that walk_forward expects (the regressor is then called 'sep_rev' in the model)."""
    revs = revs if revs is not None else ff.revisions(ff.sep_grid())
    return pd.concat([signed_signal(dates, series, y, revs) for y in years], axis=1)

"""Tests for the decisions of 2026-12-01, 17:40 (notes/plan-change-2026-12-01.md), written before the code.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request:
Driscoll-Kraay standard errors, Frisch-Waugh common coefficient, sample of the revision comparison,
June 2020 robustness.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src.evaluation import nw_lag  # noqa: E402
from src.har import HAR, BASE, driscoll_kraay  # noqa: E402
from src.splits import revision_split  # noqa: E402
from src.volatility import har_features, targets  # noqa: E402


def panel_with_common_shocks(n_tickers=8, n_dates=600, seed=0):
    """Panel where all stocks share AR(1) date shocks: cross-sectional and serial dependence."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_dates)
    common = np.zeros(n_dates)
    for t in range(1, n_dates):
        common[t] = 0.7 * common[t - 1] + rng.normal()
    rows = []
    for i in range(n_tickers):
        X = rng.normal(-9, 0.8, size=(n_dates, 3)) + common[:, None] * 0.5
        y = 0.1 * i + X @ np.array([0.3, 0.3, 0.3]) + common + rng.normal(0, 0.5, n_dates)
        rows.append(pd.DataFrame({"ticker": f"T{i}", "date": dates, "rv1": X[:, 0], "rv5": X[:, 1],
                                  "rv22": X[:, 2], "y1": y}))
    return pd.concat(rows, ignore_index=True)


def statsmodels_dk(df, L):
    """Reference: statsmodels OLS on the within-demeaned data, cov_type 'hac-groupsum' (Driscoll-Kraay)."""
    d = df.sort_values(["date", "ticker"])
    g = d.groupby("ticker")
    Xw = (d[BASE] - g[BASE].transform("mean")).to_numpy()
    yw = (d["y1"] - g["y1"].transform("mean")).to_numpy()
    t = d["date"].rank(method="dense").astype(int).to_numpy()
    r = sm.OLS(yw, Xw).fit(cov_type="hac-groupsum", cov_kwds={"time": t, "maxlags": L, "use_correction": False})
    return r.params, r.bse


def test_driscoll_kraay_matches_statsmodels():
    df = panel_with_common_shocks()
    m = HAR("pooled", BASE).fit(df, "y1")
    L = nw_lag(df["date"].nunique(), 1)
    params, bse = statsmodels_dk(df, L)
    np.testing.assert_allclose(m.slopes.to_numpy(), params, rtol=1e-10)
    np.testing.assert_allclose(m.se_dk.to_numpy(), bse, rtol=1e-8)
    assert m.dk_lag == L
    assert (m.se_dk > m.se).all()                      # common shocks: OLS standard errors too small


def test_driscoll_kraay_without_lags_is_wrong():
    df = panel_with_common_shocks()
    L = nw_lag(df["date"].nunique(), 1)
    _, bse = statsmodels_dk(df, L)
    g = df.groupby("ticker")
    Xw = (df[BASE] - g[BASE].transform("mean")).to_numpy()
    yw = (df["y1"] - g["y1"].transform("mean")).to_numpy()
    e = yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]
    wrong = driscoll_kraay(Xw, e, df["date"].to_numpy(), 0)   # lag 0 ignores the AR(1) date shocks
    assert not np.allclose(wrong, bse, rtol=0.05)


def test_frisch_waugh_equals_joint_regression():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(3):
        n = 400
        X = rng.normal(size=(n, 3))
        x = (rng.random(n) < 0.1) * rng.exponential(size=n)            # sparse, like sep_rev
        y = i + X @ rng.normal(0.3, 0.1, 3) + 0.8 * x + rng.normal(0, 0.5, n)
        rows.append(pd.DataFrame({"ticker": f"T{i}", "date": pd.bdate_range("2010-01-01", periods=n),
                                  "rv1": X[:, 0], "rv5": X[:, 1], "rv22": X[:, 2], "sep_rev": x, "y1": y}))
    df = pd.concat(rows, ignore_index=True)
    blocks = []                                       # joint design: per-stock constant and slopes, one common x
    for i, t in enumerate(sorted(df["ticker"].unique())):
        on = (df["ticker"] == t).to_numpy()[:, None]
        blocks.append(np.column_stack([np.ones(len(df)), df[BASE].to_numpy()]) * on)
    A = np.column_stack(blocks + [df["sep_rev"].to_numpy()])
    joint = np.linalg.lstsq(A, df["y1"].to_numpy(), rcond=None)[0]
    m = HAR("per_stock", BASE, common=["sep_rev"]).fit(df, "y1")
    assert m.common["sep_rev"] == pytest.approx(joint[-1], rel=1e-10)
    np.testing.assert_allclose(m.coefs.loc["T1", ["const"] + BASE].to_numpy(), joint[4:8], rtol=1e-9)
    np.testing.assert_allclose(m.predict_log(df), A @ joint, rtol=1e-10)


def test_revision_split_same_sample_from_2008():
    dates = pd.bdate_range("2007-06-01", "2017-12-29")
    rng = np.random.default_rng(2)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in "AB"], ignore_index=True)
    p = p.join(targets(p)).join(har_features(p))
    for h in (1, 5):
        s = revision_split(p, h, 2016)
        tr = p[s["train"]]
        assert tr["date"].min() == pd.Timestamp("2008-02-20")
        end = p.groupby("ticker")["date"].shift(-h)[s["train"]]
        assert end.max() <= pd.Timestamp("2015-12-31")                   # purge
        assert tr["date"].max() >= pd.Timestamp("2015-12-23")            # no validation hold-out
        assert p.loc[s["test"], "date"].dt.year.eq(2016).all()


def test_june_2020_excluded_from_std():
    revs = ff.revisions(ff.sep_grid())
    k = pd.Timestamp("2020-06-10")
    dropped = {s: r.drop(index=k) for s, r in revs.items()}
    pd.testing.assert_series_equal(ff.train_sd(revs, 2023, exclude=[k]), ff.train_sd(dropped, 2023))
    assert (ff.train_sd(revs, 2023, exclude=[k]) < ff.train_sd(revs, 2023)).all()
    pd.testing.assert_series_equal(ff.train_sd(revs, 2020, exclude=[k]), ff.train_sd(revs, 2020))

"""Tests of code/src/har.py: simulated coefficients, fixed effects, no leakage (written before the module).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request ("phase C: HAR").
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.har import HAR, BASE  # noqa: E402
from src.splits import window_split  # noqa: E402
from src.volatility import har_features, targets  # noqa: E402

BETA = np.array([0.35, 0.30, 0.25])               # true slopes of rv1, rv5, rv22


def simulated(n_tickers=20, n=1500, seed=0, per_stock=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_tickers):
        X = rng.normal(-9, 0.8, size=(n, 3))
        b = BETA + (rng.normal(0, 0.05, 3) if per_stock else 0)
        y = (-0.5 + 0.1 * i) + X @ b + rng.normal(0, 0.3, n)
        rows.append(pd.DataFrame({"ticker": f"T{i:02d}", "date": pd.bdate_range("2000-01-03", periods=n),
                                  "rv1": X[:, 0], "rv5": X[:, 1], "rv22": X[:, 2],
                                  "y1": y, "true_b": [b] * n}))
    return pd.concat(rows, ignore_index=True)


def test_pooled_fe_recovers_coefficients():
    df = simulated()
    m = HAR("pooled", BASE).fit(df, "y1")
    np.testing.assert_allclose(m.slopes, BETA, atol=0.02)
    assert len(m.intercepts) == 20                                   # one intercept per stock
    np.testing.assert_allclose(m.intercepts.to_numpy(), -0.5 + 0.1 * np.arange(20), atol=0.2)


def test_per_stock_recovers_coefficients():
    df = simulated(per_stock=True, n=6000)          # SE ~ 0.005 per coefficient, so +-0.02 is ~4 SE
    m = HAR("per_stock", BASE).fit(df, "y1")
    for t, g in df.groupby("ticker"):
        np.testing.assert_allclose(m.coefs.loc[t, BASE].to_numpy(), g["true_b"].iloc[0], atol=0.02)


def test_forecasts_positive_and_c_from_training_only():
    df = simulated()
    m = HAR("pooled", BASE).fit(df, "y1")
    assert m.c == pytest.approx(np.exp(df["y1"] - m.predict_log(df)).mean())
    assert (m.predict_var(df) > 0).all()


@pytest.fixture(scope="module")
def panel():
    dates = pd.bdate_range("2004-01-02", "2009-12-31")
    rng = np.random.default_rng(3)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B", "C")], ignore_index=True)
    return p.join(targets(p)).join(har_features(p))


@pytest.mark.parametrize("kind", ["pooled", "per_stock"])
@pytest.mark.parametrize("h", [1, 5])
def test_no_leakage(panel, kind, h):
    """Changing every variance after t changes neither the forecast made at t nor the coefficients."""
    s = window_split(panel, h, 2008)
    m = HAR(kind, BASE).fit(panel[s["train"]], f"y{h}")
    t = pd.Timestamp("2008-06-02")
    at_t = panel["date"] == t
    before = m.predict_log(panel[at_t])
    p2 = panel[["ticker", "date", "gk"]].copy()
    p2.loc[p2["date"] > t, "gk"] *= 50
    p2 = p2.join(targets(p2)).join(har_features(p2))
    m2 = HAR(kind, BASE).fit(p2[s["train"]], f"y{h}")
    np.testing.assert_array_equal(m2.predict_log(p2[at_t]), before)
    pd.testing.assert_frame_equal(m2.coefs, m.coefs)

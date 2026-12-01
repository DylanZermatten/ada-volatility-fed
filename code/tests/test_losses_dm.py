"""Tests of code/src/losses.py and code/src/evaluation.py (written before the modules).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("phase C: HAR, losses, Diebold-Mariano"); rules in docs/analysis_plan.md (B4, B5).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import dm_test, holm, nw_lag  # noqa: E402
from src.losses import bias_constant, daily_mean, mse, qlike, to_variance  # noqa: E402


def test_qlike_by_hand_on_3_rows():
    s2, f = np.array([1e-4, 4e-4, 2.5e-5]), np.array([2e-4, 4e-4, 1e-4])
    by_hand = [r - math.log(r) - 1 for r in s2 / f]                  # 0.5 - ln 0.5 - 1, 0, 0.25 - ln 0.25 - 1
    np.testing.assert_allclose(qlike(s2, f), by_hand, rtol=1e-12)
    assert qlike(s2, f)[1] == 0 and (qlike(s2, f) >= 0).all()
    np.testing.assert_allclose(mse(s2, f), (s2 - f) ** 2, rtol=1e-12)


def test_forecast_not_positive_raises():
    with pytest.raises(ValueError):
        qlike(np.array([1e-4]), np.array([0.0]))
    with pytest.raises(ValueError):
        to_variance(np.array([1e6]), 1.0)                           # exp overflows to inf
    with pytest.raises(ValueError):
        to_variance(np.array([-9.0, np.nan]), 1.0)


def test_bias_constant_and_back_to_variance():
    resid = np.array([0.1, -0.2, 0.3])
    c = bias_constant(resid)
    assert c == pytest.approx(np.exp(resid).mean())
    np.testing.assert_allclose(to_variance(np.array([-9.0]), c), c * np.exp(-9.0))


def test_daily_mean_one_value_per_date():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 2 + ["2020-01-03"] * 2),
                       "ticker": ["A", "B"] * 2, "loss": [1.0, 3.0, 2.0, 4.0]})
    m = daily_mean(df, "loss")
    assert list(m) == [2.0, 3.0] and m.index.is_unique and isinstance(m.index, pd.DatetimeIndex)


def test_nw_lag_rule():
    assert nw_lag(4700, 1) == math.floor(4 * (4700 / 100) ** (2 / 9)) == 9
    assert nw_lag(100, 5) == 4 and nw_lag(10, 5) == 4                # max(h - 1, rule)


def test_dm_matches_statsmodels_hac():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=800)
    d = pd.Series(0.05 + np.convolve(rng.normal(size=804), np.ones(5) / 5, "valid"), index=idx)
    res = dm_test(d, h=5)
    ols = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC",
                                                     cov_kwds={"maxlags": res["lag"], "use_correction": False})
    assert res["stat"] == pytest.approx(ols.tvalues[0], rel=1e-10)
    assert res["pvalue"] == pytest.approx(ols.pvalues[0], rel=1e-8) and res["T"] == 800


def test_dm_requires_one_value_per_date():
    d = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-02", "2020-01-02"]))
    with pytest.raises(AssertionError):
        dm_test(d, h=1)


def test_holm():
    adj = holm({"T1": 0.01, "T2": 0.04, "T3": 0.03, "T4": 0.20})
    assert adj["p_holm"].to_dict() == pytest.approx({"T1": 0.04, "T3": 0.09, "T2": 0.09, "T4": 0.20})
    assert adj["reject_5pct"].to_dict() == {"T1": True, "T3": False, "T2": False, "T4": False}


def test_dm_size_same_distribution():
    """Two loss series with the same law: rejection rate in [3 %, 7 %] over 1000 simulations."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2010-01-01", periods=500)
    rej = [dm_test(pd.Series(rng.exponential(size=500) - rng.exponential(size=500), index=idx), h=1)["pvalue"] < 0.05
           for _ in range(1000)]
    assert 0.03 <= np.mean(rej) <= 0.07


def test_nw_lags_fix_overrejection_for_ma_losses():
    """d_t = MA(4) with mean 0 (as for h = 5): without lags the test over-rejects, with NW lags it does not.

    T = 4700, about the number of test dates 2008-2026 (rejection 6.6 % with L = 9, 38 % without lags).
    With T = 500 the Bartlett lags only bring 38 % down to 9.7 % (known small-sample distortion)."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2008-01-02", periods=4700)
    rej_nw, rej_iid = [], []
    for _ in range(1000):
        d = pd.Series(np.convolve(rng.normal(size=4704), np.ones(5), "valid"), index=idx)
        rej_nw.append(dm_test(d, h=5)["pvalue"] < 0.05)
        rej_iid.append(dm_test(d, h=5, lag=0)["pvalue"] < 0.05)
    assert np.mean(rej_iid) > 0.20 and 0.03 <= np.mean(rej_nw) <= 0.07


def test_floored_target_window():
    from src.evaluation import floored_target
    p = pd.DataFrame({"ticker": "A", "date": pd.bdate_range("2020-01-01", periods=8),
                      "floored": [False, False, False, False, True, False, False, False]})
    assert list(floored_target(p, 1)) == [False, False, False, True, False, False, False, False]
    assert list(floored_target(p, 5)) == [True, True, True, True, False, False, False, False]


def test_dm_pair_sign_and_rows():
    from src.evaluation import dm_pair
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"ticker": np.repeat(["A", "B"], 300), "date": np.tile(idx, 2)})
    a = base.assign(qlike=rng.exponential(size=600))
    b = base.assign(qlike=a["qlike"] + 0.5 + rng.normal(0, 0.1, 600))   # B worse by 0.5 on average
    r = dm_pair(a, b, 1, "qlike")
    assert r["mean_d"] == pytest.approx(-0.5, abs=0.02) and r["stat"] < -10 and r["T"] == 300 and r["n_rows"] == 600

"""Tests of code/src/volatility.py (run: pytest code/tests -q).

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("tests: GK by hand, h = 5 target, alignment, no leakage"), reviewed by Dylan.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # makes `src` importable
from src.config import RAW  # noqa: E402
from src.volatility import apply_floor, gk_variance, har_features, targets  # noqa: E402


def toy(values, ticker="AAA"):
    """Panel of one ticker with given (already floored) variances."""
    dates = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.DataFrame({"ticker": ticker, "date": dates, "gk": np.asarray(values, float)})


def assert_y1_aligned(panel, y1):
    """y1 on day t must equal ln v on day t+1 (same ticker)."""
    expected = np.log(panel["gk"].to_numpy()[1:])
    np.testing.assert_allclose(y1.to_numpy()[:-1], expected, rtol=0, atol=1e-12)
    assert np.isnan(y1.iloc[-1])


def test_gk_by_hand_on_real_row():
    row = pd.read_csv(RAW / "prices_all.csv.gz", nrows=1).iloc[0]
    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    by_hand = 0.5 * math.log(h / l) ** 2 - (2 * math.log(2) - 1) * math.log(c / o) ** 2
    got = gk_variance(pd.DataFrame([row])).iloc[0]
    assert abs(got - by_hand) < 1e-12


def test_floor_and_mask():
    v, mask = apply_floor(pd.Series([0.0, 5e-9, 1e-4]))
    assert v.tolist() == [1e-8, 1e-8, 1e-4] and mask.tolist() == [True, True, False]


def test_h5_target_is_log_of_mean():
    y = targets(toy([9.0, 1, 1, 1, 1, 16]))  # row 0: next five = 1, 1, 1, 1, 16
    assert y["y5"].iloc[0] == pytest.approx(math.log(4), abs=1e-12)
    assert y["y5"].iloc[1:].isna().all()     # fewer than five future days


def test_y1_equals_log_v_next_day():
    p = toy(np.exp(np.random.default_rng(0).normal(-8, 1, 30)))
    assert_y1_aligned(p, targets(p)["y1"])


def test_shifted_target_is_detected():
    p = toy(np.exp(np.random.default_rng(1).normal(-8, 1, 30)))
    wrong = np.log(p["gk"])                  # target shifted by one day (uses v_t)
    with pytest.raises(AssertionError):
        assert_y1_aligned(p, wrong)


def test_rv5_uses_nothing_after_t():
    p = toy(np.exp(np.random.default_rng(2).normal(-8, 1, 40)))
    t = 25
    before = har_features(p).loc[t, "rv5"]
    p.loc[t + 1, "gk"] *= 100                # change v at t+1 only
    assert har_features(p).loc[t, "rv5"] == before
    assert before == pytest.approx(math.log(p.loc[t - 4:t, "gk"].mean()), abs=1e-12)


def test_no_mixing_between_tickers():
    p = pd.concat([toy([1.0] * 30, "AAA"), toy([4.0] * 30, "BBB")], ignore_index=True)
    f, y = har_features(p), targets(p)
    assert f.loc[p["ticker"] == "BBB", "rv22"].iloc[:21].isna().all()
    assert np.isnan(y.loc[29, "y1"]) and y.loc[29 - 5, "y5"] == pytest.approx(0.0)

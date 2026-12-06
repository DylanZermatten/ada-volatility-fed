"""Announcement days, crises and the Brown-Forsythe criterion (decisions Q21a-Q23a of 2026-12-05).

Origin: written by Claude Code (Anthropic) on 2026-12-05 at Dylan Zermatten's request.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import subperiods as sp  # noqa: E402

T = pd.Timestamp
D = pd.bdate_range("2008-01-01", "2008-03-31")


def test_target_meets_uses_the_target_period():
    days = [D[10]]
    assert list(np.flatnonzero(sp.target_meets(D, days, 1))) == [9]                 # origin t forecasts t+1
    assert list(np.flatnonzero(sp.target_meets(D, days, 5))) == [5, 6, 7, 8, 9]


def test_cells_around_a_meeting_q21a():
    m = pd.DatetimeIndex([D[20]])
    cells, win, cal = sp.date_cells(D, D, m, 1)
    assert list(win.index) == [D[19], D[20], D[21]]
    assert list(np.flatnonzero(cells["announcement [-1,+1]"])) == [18, 19, 20]     # targets m-1, m, m+1
    cells5, _, _ = sp.date_cells(D, D, m, 5)
    assert list(np.flatnonzero(cells5["announcement [-1,+1]"])) == list(range(14, 21))
    assert (cells["other days"] == ~cells["announcement [-1,+1]"]).all()
    assert sp.meetings_in(cells["announcement [-1,+1]"], win, 1, cal) == 1 and sp.meetings_in(cells["other days"], win, 1, cal) == 0


def test_targets_after_the_last_origin_are_seen():
    """A meeting after the last test origin still counts when the target period reaches it (h = 5)."""
    m = pd.DatetimeIndex([D[-2]])
    origins = D[:-5]                                                    # last origin: target period D[-5]..D[-1]
    cells, win, cal = sp.date_cells(D, origins, m, 5)
    ann = cells["announcement [-1,+1]"]
    assert ann.index.equals(origins) and ann.iloc[-1] and sp.meetings_in(ann, win, 5, cal) == 1


def test_cancelled_meeting_is_not_an_announcement_q22a():
    from src.fed_features import load_calendar
    ann = sp.announcement_days(load_calendar())
    y2020 = ann[ann.year == 2020]
    assert len(y2020) == 7 and T("2020-03-18") not in y2020
    assert T("2020-03-15") not in ann and T("2020-03-03") not in ann and T("2020-03-02") not in ann
    assert (pd.Series(ann.year).value_counts().drop(2020) == 8).all()


def test_crisis_windows_are_the_plan_dates():
    assert sp.CRISES == {"2008-2009": ("2008-09-15", "2009-06-30"), "2020": ("2020-02-20", "2020-06-30"),
                         "2022": ("2022-01-03", "2022-12-30")}
    d = pd.bdate_range("2020-02-01", "2020-07-31")
    cr = sp.target_meets(d, sp.crisis_days(d, "2020"), 1)
    assert d[cr.to_numpy()][0] == T("2020-02-19") and d[cr.to_numpy()][-1] == T("2020-06-29")


def test_brown_forsythe_uses_2002_2007_targets_only():
    from src.volatility import har_features, targets
    dates = pd.bdate_range("2002-01-02", "2008-12-31")
    rng = np.random.default_rng(1)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B", "C")], ignore_index=True)
    p = p.join(targets(p)).join(har_features(p))
    meetings = pd.DatetimeIndex([d for d in dates[40::30]])
    r = sp.brown_forsythe(p, meetings)
    assert r["last_target"] <= T("2007-12-31").date()
    ms = meetings[(meetings >= pd.Timestamp(r["first_target"])) & (meetings <= T("2007-12-31"))]
    assert r["meetings"] == len(ms) and r["n_window_days"] == 3 * len(ms)
    assert 0 <= r["pvalue"] <= 1


def test_brown_forsythe_detects_a_dispersion_difference():
    """The project's function (not scipy directly, Codex review of 5.12, m9) detects a common shock with 3 times
    the dispersion on the target days [-1, +1] around meetings, and finds nothing without the effect."""
    from src.volatility import har_features, targets
    dates = pd.bdate_range("2002-01-02", "2007-12-31")
    meetings = pd.DatetimeIndex(dates[60::30])
    near = pd.Series(dates, index=dates).isin(sp.announcement_windows(dates, meetings).index).to_numpy()

    def panel(scale):
        rng = np.random.default_rng(7)
        common = rng.normal(0, 0.3, len(dates)) * np.where(near, scale, 1.0)
        p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(-8 + common + rng.normal(0, 0.3, len(dates)))})
                       for t in ("A", "B", "C", "D")], ignore_index=True)
        return p.join(targets(p)).join(har_features(p))

    with_effect, without = sp.brown_forsythe(panel(3.0), meetings), sp.brown_forsythe(panel(1.0), meetings)
    assert with_effect["pvalue"] < 1e-6 and with_effect["sd_window"] > 2 * with_effect["sd_other"]
    assert without["pvalue"] > 0.01 and not without["gp_triggered"]


def test_mean_acf_of_white_noise_is_small():
    rng = np.random.default_rng(3)
    r = pd.DataFrame({"ticker": np.repeat(["A", "B"], 2000), "date": np.tile(pd.bdate_range("2010-01-01", periods=2000), 2),
                      "resid": rng.normal(size=4000)})
    acf = sp.mean_acf(r, 5)
    assert acf[0] == 1 and (acf[1:].abs() < 0.06).all()


def _toy(h=1):
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2010-01-04", periods=200)
    panel = pd.DataFrame({"ticker": np.repeat(["A", "B"], 200), "date": np.tile(dates, 2),
                          "rv22": rng.normal(-8, 1, 400), f"y{h}": rng.normal(-8, 1, 400), "floored": False})
    panel.loc[5, "floored"] = True                                      # A, day 5: target of origin day 4
    fc = panel[["ticker", "date"]].assign(f=np.exp(rng.normal(-8, 1, 400)), qlike=rng.random(400), mse=rng.random(400))
    uni = pd.DataFrame({"ticker": ["A", "B"], "sector": ["X", "Y"]})
    return panel, fc, uni


def test_error_rows_groups():
    panel, fc, uni = _toy()
    r = sp.error_rows({"LSTM": fc, "HAR*": fc.assign(qlike=0.0)}, panel, uni, 1)
    a = r[r["model"] == "LSTM"]
    assert len(r) == 800 and set(a["rv22_quintile"]) == {1, 2, 3, 4, 5} and (a["rv22_quintile"].value_counts() == 80).all()
    assert (a["surprise_group"] == "peaks (top decile)").sum() == 40 and (a["surprise_group"] == "calm returns (bottom decile)").sum() == 40
    assert np.allclose(a["err"], np.log(fc["f"]) - panel["y1"])
    g = sp.error_groups(r, "sector")
    assert set(g["sector"]) == {"X", "Y"} and (g["rows"] == 200).all()


def test_worst_dates_flags_floored_targets():
    panel, fc, uni = _toy()
    fc.loc[4, "qlike"] = 50.0                                           # A, origin day 4: worst date
    r = sp.error_rows({"LSTM": fc, "HAR*": fc.assign(qlike=0.0)}, panel, uni, 1)
    w = sp.worst_dates(r, panel, 1, "LSTM", "HAR*", 3)
    assert w["origin"].iloc[0] == panel["date"].iloc[4].date() and w["stocks_with_floored_target"].tolist()[0] == 1
    assert w["target_start"].iloc[0] == w["target_end"].iloc[0] == panel["date"].iloc[5].date()     # Q21a, m1
    assert (w["qlike_HAR*"] == 0).all() and w["stocks_with_floored_target"].tolist()[1:] == [0, 0]
    assert {"mse_LSTM", "mse_HAR*"} <= set(w.columns)                                              # item 1
    w5 = sp.worst_dates(sp.error_rows({"LSTM": fc, "HAR*": fc}, panel.rename(columns={"y1": "y5"}), uni, 5), panel, 5, "LSTM", "HAR*", 1)
    assert w5["target_start"].iloc[0] == panel["date"].iloc[5].date() and w5["target_end"].iloc[0] == panel["date"].iloc[9].date()


def test_coef_bands_and_binned_residuals():
    coefs = pd.DataFrame({"ticker": list("ABCDEFGHIJ"), "year": 2026, "const": np.arange(10.0), "rv1": 1.0, "rv5": 2.0, "rv22": 3.0})
    b = sp.coef_bands(coefs).set_index("coef")
    assert b.loc["const", "median"] == 4.5 and b.loc["rv22", "q10"] == 3.0
    pred = pd.DataFrame({"yhat": np.arange(100.0), "resid": np.r_[np.zeros(50), np.ones(50)]})
    br = sp.binned_residuals(pred, 4)
    assert br["resid_mean"].tolist() == [0, 0, 1, 1] and (br["rows"] == 25).all()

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


def test_lstm_bias_constant_on_training_rows(panel):
    """c = mean exp(training residual) in log-variance, the same function as HAR (P-004)."""
    import torch
    from src.losses import bias_constant
    from src.models import LSTMVol, predict, train_bias_constant
    s = window_split(panel, 1, 2008)
    rows = np.flatnonzero(s["train"].to_numpy())
    ds = WindowDataset(panel, rows, 1, norm_stats(panel, s["train"]))
    torch.manual_seed(0)
    m = LSTMVol(hidden=4)
    assert train_bias_constant(m, ds) == pytest.approx(bias_constant(ds.y_log[rows] - predict(m, ds)))


def fed_panel(panel):
    rng = np.random.default_rng(5)
    return panel.assign(fomc_next_1=(rng.random(len(panel)) < 0.04).astype(float),
                        sep_rev=np.where(rng.random(len(panel)) < 0.02, rng.exponential(size=len(panel)), 0.0))


def test_fed_channels_shape_and_no_leakage(panel):
    """Fed channels at each of the 22 steps; changing data after t leaves the window of t unchanged."""
    from src.models import fed_channel_stats
    p = fed_panel(panel)
    s = window_split(p, 1, 2008)
    rows = np.flatnonzero(s["train"].to_numpy())
    extra = ["fomc_next_1", "sep_rev"]
    cs = fed_channel_stats(p, s["train"], extra)
    ds = WindowDataset(p, rows, 1, norm_stats(p, s["train"]), extra, cs)
    x, _ = ds[[100]]
    assert x.shape == (1, 22, 3)
    r = rows[100]
    np.testing.assert_allclose(x[0, :, 1].numpy(), p["fomc_next_1"].to_numpy()[r - 21:r + 1])   # 0/1 kept as is
    sr = (p["sep_rev"].to_numpy()[r - 21:r + 1] - cs["sep_rev"]["mean"]) / cs["sep_rev"]["std"]
    np.testing.assert_allclose(x[0, :, 2].numpy(), sr, rtol=1e-5, atol=1e-6)
    p2 = p.copy()
    later = p2["date"] > p2.loc[r, "date"]
    p2.loc[later, ["fomc_next_1", "sep_rev", "gk"]] = [1.0, 9.0, 1.0]
    ds2 = WindowDataset(p2, rows, 1, norm_stats(p, s["train"]), extra, cs)
    np.testing.assert_array_equal(ds2[[100]][0].numpy(), x.numpy())


def test_sep_rev_standardisation_uses_training_only(panel):
    from src.models import fed_channel_stats
    p = fed_panel(panel)
    s = window_split(p, 1, 2008)
    cs = fed_channel_stats(p, s["train"], ["sep_rev"])
    p2 = p.copy()
    p2.loc[~s["train"], "sep_rev"] = 50.0                         # change every non-training row
    assert fed_channel_stats(p2, s["train"], ["sep_rev"]) == cs
    tr = p.loc[s["train"], "sep_rev"]
    assert (cs["sep_rev"]["mean"], cs["sep_rev"]["std"]) == pytest.approx((tr.mean(), tr.std()))


def test_val_qlike_matches_losses():
    from src.losses import daily_mean, qlike
    from src.tuning import val_qlike
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"date": np.repeat(pd.bdate_range("2007-01-02", periods=50), 4),
                       "y": rng.normal(-9, 1, 200), "yhat": rng.normal(-9, 1, 200)})
    c = 1.3
    by_hand = daily_mean(df.assign(q=qlike(np.exp(df["y"]), c * np.exp(df["yhat"]))), "q").mean()
    assert val_qlike(df, c) == pytest.approx(by_hand, rel=1e-12)


def test_tuning_one_variable_at_a_time():
    from src.tuning import CONFIG_A, step_configs
    s1 = step_configs(1, CONFIG_A)
    assert s1 == [CONFIG_A, {**CONFIG_A, "hidden": 16}]
    best = {**CONFIG_A, "hidden": 16}
    assert step_configs(2, best) == [{**best, "lr": 3e-4}]
    assert step_configs(3, {**best, "lr": 3e-4}) == [{**best, "lr": 3e-4, "dropout": 0.1}]


@pytest.mark.parametrize("h", [1, 5])
def test_validation_and_its_targets_before_test(panel, h):
    """Early-stopping validation: every validation date AND its target end (t+h) is strictly before the
    first test date; training targets end before the first validation date (purge)."""
    for year in (2007, 2008):
        s = window_split(panel, h, year)
        end = panel.groupby("ticker")["date"].shift(-h)
        first_test = panel.loc[s["test"], "date"].min()
        assert panel.loc[s["val"], "date"].max() < first_test and end[s["val"]].max() < first_test
        assert end[s["val"]].max() <= pd.Timestamp(f"{year - 1}-12-31")
        assert end[s["train"]].max() < panel.loc[s["val"], "date"].min()


def test_revision_specs_train_from_2008_02_20():
    """Q14a: LSTM + calendar + sep_rev and its comparator train on origins from 2008-02-20; others unchanged."""
    from src.run_parallel import features, training_mask
    dates = pd.bdate_range("2006-01-02", "2017-12-29")
    rng = np.random.default_rng(4)
    p = pd.DataFrame({"ticker": "A", "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
    p = p.join(targets(p)).join(har_features(p))
    s = window_split(p, 1, 2016)
    for spec in ("calendar08", "calendar_sep"):
        tr = training_mask(p, s, spec)
        assert p.loc[tr, "date"].min() == pd.Timestamp("2008-02-20") and not (tr & s["val"]).any()
    assert training_mask(p, s, "calendar").equals(s["train"])
    assert features("calendar_sep", 5) == ["fomc_next_5", "sep_next_5", "sep_rev"]
    assert features("calendar08", 1) == features("calendar", 1)

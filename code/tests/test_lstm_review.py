"""Tests written after the external review of the LSTM code (2026-12-02), before the corrections.

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request ("check every point
of the review yourself"). Each test fails on the code as it was before the correction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fed_features as ff  # noqa: E402
from src.models import LSTMVol, WindowDataset, fit, predict_z  # noqa: E402
from src.splits import norm_stats, window_split  # noqa: E402
from src.volatility import har_features, targets  # noqa: E402

T = pd.Timestamp


@pytest.fixture(scope="module")
def panel():
    dates = pd.bdate_range("2005-01-03", "2009-12-31")
    rng = np.random.default_rng(11)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B")], ignore_index=True)
    return p.join(targets(p)).join(har_features(p))


def test_norm_stats_ignore_prices_before_first_window(panel):
    """Point 3: statistics on the union of the windows actually used (first origin - 21 to last origin)."""
    s = window_split(panel, 1, 2009)
    train = s["train"] & (panel["date"] >= T("2007-03-01"))       # training starts later than the panel
    st = norm_stats(panel, train)
    q = panel.copy()
    first_window = q.loc[train, "date"].min() - pd.offsets.BDay(21)
    q.loc[q["date"] < first_window, "gk"] *= 7
    pd.testing.assert_frame_equal(norm_stats(q, train), st)


def test_norm_stats_unchanged_when_training_starts_with_the_panel(panel):
    s = window_split(panel, 1, 2009)
    st = norm_stats(panel, s["train"])
    logv = np.log(panel["gk"])
    for t, g in panel.groupby("ticker"):
        last = panel.loc[s["train"] & (panel["ticker"] == t), "date"].max()
        assert st.loc[t, "mean"] == pytest.approx(logv[g.index][g["date"] <= last].mean())


def test_revision_scale_frozen_before_validation():
    """Point 2: with `before`, the std of R_k uses only publications before that date, from raw revisions."""
    revs = ff.revisions(ff.sep_grid())
    cut = T("2015-01-02")                                           # first validation date for a 2016 test
    R = ff.revision_index(2016, revs, before=cut)
    r2 = {s: v.copy() for s, v in revs.items()}
    for v in r2.values():
        v.loc[v.index >= cut] *= 10                                 # change every publication from the cut on
    R2 = ff.revision_index(2016, r2, before=cut)
    pd.testing.assert_series_equal(R[R.index < cut], R2[R2.index < cut])
    assert ff.revision_index(2016, revs)[T("2008-02-20")] != pytest.approx(R[T("2008-02-20")])


def test_dataset_scalar_index(panel):
    s = window_split(panel, 1, 2009)
    ds = WindowDataset(panel, np.flatnonzero(s["train"]), 1, norm_stats(panel, s["train"]))
    x, y = ds[0]
    assert tuple(x.shape) == (22, 1) and y.ndim == 0


def test_fit_restores_best_weights():
    """Validation targets mirrored around -9: what the network learns on training makes validation worse,
    so the best epoch is not the last one and the kept weights must be those of the best epoch."""
    import torch
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2005-01-03", "2009-12-31")
    rows = []
    for tk in ("A", "B"):                                            # persistent AR(1) log-variance: learnable
        lv = np.zeros(len(dates))
        for i in range(1, len(dates)):
            lv[i] = 0.95 * lv[i - 1] + rng.normal(0, 0.3)
        rows.append(pd.DataFrame({"ticker": tk, "date": dates, "gk": np.exp(-9 + lv)}))
    panel = pd.concat(rows, ignore_index=True)
    panel = panel.join(targets(panel)).join(har_features(panel))
    s = window_split(panel, 1, 2009)
    st = norm_stats(panel, s["train"])
    tr = WindowDataset(panel, np.flatnonzero(s["train"]), 1, st)
    mirrored = panel.assign(y1=-18.0 - panel["y1"])
    va = WindowDataset(mirrored, np.flatnonzero(s["val"]), 1, st)
    torch.manual_seed(0)
    m = LSTMVol(hidden=4)
    hist = fit(m, tr, va, lr=0.02, seed=0, max_epochs=5, patience=5)
    assert hist["val_mse_z"].idxmin() < len(hist) - 1                # the test is meaningful
    val = float(np.mean((predict_z(m, va) - va.y[va.rows]) ** 2))
    assert val == pytest.approx(hist["val_mse_z"].min(), rel=1e-6)
    assert hist.attrs["best_epoch"] == hist["val_mse_z"].idxmin() + 1


def test_val_qlike_is_mean_of_daily_means_with_unequal_days():
    from src.losses import daily_mean, qlike
    from src.tuning import val_qlike
    df = pd.DataFrame({"date": pd.to_datetime(["2007-01-02"] * 3 + ["2007-01-03"]),
                       "y": [-9.0, -8.0, -10.0, -7.0], "yhat": [-9.0, -9.0, -9.0, -9.0]})
    expected = daily_mean(df.assign(q=qlike(np.exp(df["y"]), np.exp(df["yhat"]))), "q").mean()
    assert val_qlike(df, 1.0) == pytest.approx(expected) and expected != pytest.approx(
        float(qlike(np.exp(df["y"]), np.exp(df["yhat"])).mean()))


def test_val_qlike_raises_on_nan():
    from src.tuning import val_qlike
    df = pd.DataFrame({"date": pd.to_datetime(["2007-01-02"] * 2), "y": [-9.0, np.nan], "yhat": [-9.0, -9.0]})
    with pytest.raises(ValueError):
        val_qlike(df, 1.0)


def test_zero_channel_weights_stay_at_initial_values():
    """Point 4 (constant channel): an input that is always 0 in training gets no gradient, so its LSTM input
    weights keep their random initial values and act only at test time."""
    import torch
    torch.manual_seed(0)
    m = LSTMVol(hidden=4, input_size=2)
    w0 = m.lstm.weight_ih_l0.detach().clone()
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    x = torch.randn(64, 22, 2)
    x[:, :, 1] = 0.0
    for _ in range(20):
        opt.zero_grad()
        loss = ((m(x) - torch.randn(64)) ** 2).mean()
        loss.backward()
        opt.step()
    w1 = m.lstm.weight_ih_l0.detach()
    assert torch.equal(w1[:, 1], w0[:, 1]) and not torch.equal(w1[:, 0], w0[:, 0])


def test_launcher_plans_one_configuration_per_horizon():
    from src.launch_lstm import plan
    a, b = {"hidden": 32, "lr": 1e-3, "dropout": 0.0}, {"hidden": 16, "lr": 1e-3, "dropout": 0.0}
    jobs = plan({1: a, 5: b})
    assert {(j["spec"], j["h"]) for j in jobs} == {(s, h) for s in ("base", "calendar", "calendar08", "calendar_sep")
                                                   for h in (1, 5)}
    for j in jobs:
        assert j["config"] == (a if j["h"] == 1 else b)
        assert list(j["years"]) == (list(range(2016, 2027)) if j["spec"] in ("calendar08", "calendar_sep")
                                    else list(range(2008, 2027)))


def test_resume_retrains_an_invalid_file(tmp_path):
    """Empty or missing files are never reused (full checks: test_review_decisions.py)."""
    from src.run_parallel import valid_output
    keys = pd.DataFrame({"part": ["val"], "ticker": ["A"], "date": [T("2007-01-02")], "y": [-9.0]})
    empty = tmp_path / "empty.csv.gz"
    empty.write_bytes(b"")
    assert not valid_output(empty, {}, keys) and not valid_output(tmp_path / "missing.csv.gz", {}, keys)

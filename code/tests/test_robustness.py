"""Robustness checks R1-R5 (decisions Q26a-Q32a of 2026-12-05, docs/plan-change-2026-12-05-robustness.md).

Origin: written by Claude Code (Anthropic) on 2026-12-05 at Dylan Zermatten's request.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import robustness as rb  # noqa: E402
from src.config import PROCESSED, RAW  # noqa: E402

needs_panel = pytest.mark.skipif(not (PROCESSED / "panel_gk.pkl").exists(), reason="needs data/processed/panel_gk.pkl")


def test_parkinson_formula():
    df = pd.DataFrame({"open": [10.0], "high": [11.0], "low": [9.0], "close": [10.5]})
    assert rb.parkinson_variance(df).item() == pytest.approx(np.log(11 / 9) ** 2 / (4 * np.log(2)), rel=1e-14)


def test_draw_is_fixed_and_among_the_367():
    q = pd.read_csv(RAW / "data_quality.csv")
    a, b = rb.drawn_tickers(q), rb.drawn_tickers(q)
    full = set(q.loc[q["coverage"] >= 0.99, "ticker"])
    assert a == b and len(a) == 100 and len(set(a)) == 100 and set(a) <= full and len(full) == 367
    assert a == sorted(a)


def _toy_panel():
    dates = pd.bdate_range("2002-01-02", "2010-12-31")
    rng = np.random.default_rng(0)
    rows = []
    for t in ("A", "B"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        o = c * np.exp(rng.normal(0, 0.005, len(dates)))
        hi, lo = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
        rows.append(pd.DataFrame({"date": dates, "open": o, "high": hi, "low": lo, "close": c, "adj_close": c,
                                  "volume": 1000.0, "ticker": t}))
    return pd.concat(rows, ignore_index=True)


def test_build_panel_both_estimators():
    raw = _toy_panel()
    gk = rb.build_panel(raw, ["A", "B"], "gk")
    pk = rb.build_panel(raw, ["A", "B"], "parkinson")
    assert list(gk.columns) == list(pk.columns) and len(gk) == len(raw)
    assert np.allclose(pk["gk_raw"], rb.parkinson_variance(pk))
    a = pk[pk["ticker"] == "A"].reset_index(drop=True)
    assert a.loc[30, "rv5"] == pytest.approx(np.log(a.loc[26:30, "gk"].mean()))
    assert a.loc[30, "y1"] == pytest.approx(np.log(a.loc[31, "gk"]))
    assert {"fomc_next_1", "sep_next_5"} <= set(pk.columns)


def test_variant_splits():
    p = rb.build_panel(_toy_panel(), ["A", "B"], "gk")
    base = rb.variant_split(p, 1, 2010, "base")
    roll = rb.variant_split(p, 1, 2010, "rolling")
    full = rb.variant_split(p, 1, 2010, "full")
    first = p.loc[roll["train"], "date"].min()
    assert first >= base["val_start"] - pd.DateOffset(years=5) and first < base["val_start"] - pd.DateOffset(years=5) + pd.Timedelta(days=7)
    assert (roll["train"] <= base["train"]).all() and (roll["val"] == base["val"]).all()
    # R5 (Q29a, Codex review B3): every usable origin whose target ends by 31.12.2009, rebuilt here from the dates
    nxt = p.groupby("ticker")["date"].shift(-1)
    expected = p["rv22"].notna() & p["y1"].notna() & (nxt <= pd.Timestamp("2009-12-31"))
    assert (full["train"] == expected).all() and (full["test"] == base["test"]).all()
    assert (full["train"] & ~(base["train"] | base["val"])).sum() == 2              # 1 origin per stock at h = 1
    full5 = rb.variant_split(p, 5, 2010, "full")
    nxt5 = p.groupby("ticker")["date"].shift(-5)
    assert (full5["train"] == (p["rv22"].notna() & p["y5"].notna() & (nxt5 <= pd.Timestamp("2009-12-31")))).all()
    r08, b08 = rb.variant_split(p, 1, 2008, "rolling"), rb.variant_split(p, 1, 2008, "base")
    assert (r08["train"] == b08["train"]).all()                         # first window identical (Q31a)
    w44 = rb.variant_split(p, 1, 2008, "window44")
    pos = p.groupby("ticker").cumcount()
    assert pos[w44["train"]].min() == 43 and (w44["test"] == b08["test"]).all()


@needs_panel
def test_rolling_first_window_equals_expanding_on_the_panel():
    p = pd.read_pickle(PROCESSED / "panel_gk.pkl")
    for h in (1, 5):
        assert (rb.variant_split(p, h, 2008, "rolling")["train"] == rb.variant_split(p, h, 2008, "base")["train"]).all()


@needs_panel
def test_r5_trains_on_the_whole_purged_sample_of_the_panel():
    """Codex review of 5.12, B3: the origins left between training and validation are back in R5 (fold 2008)."""
    p = pd.read_pickle(PROCESSED / "panel_gk.pkl")
    for h, days in ((1, ["2006-12-27"]), (5, ["2006-12-14", "2006-12-15", "2006-12-18", "2006-12-19", "2006-12-20"])):
        base, full = rb.variant_split(p, h, 2008, "base"), rb.variant_split(p, h, 2008, "full")
        extra = full["train"] & ~(base["train"] | base["val"])
        assert extra.sum() == 100 * h and sorted(p.loc[extra, "date"].dt.strftime("%Y-%m-%d").unique()) == days
        assert ((base["train"] | base["val"]) <= full["train"]).all()


def test_lstm_tasks_cover_every_variant():
    from src.robust_lstm import configs, tasks
    t = tasks(list(rb.VARIANTS), configs())
    assert len(t) == 6 * 2 * 19 * 3 and len(set((a, b, c, d) for a, b, c, d, _ in t)) == len(t)
    assert {tuple(sorted(x[4].items())) for x in t if x[1] == 5} == {(("dropout", 0.0), ("hidden", 16), ("lr", 0.001))}


def test_fit_fixed_runs_exactly_the_given_epochs():
    import torch
    from src.models import LSTMVol, WindowDataset
    from src.robust_lstm import fit_fixed
    from src.splits import norm_stats
    p = rb.build_panel(_toy_panel(), ["A", "B"], "gk")
    s = rb.variant_split(p, 1, 2008, "full")
    ds = WindowDataset(p, np.flatnonzero(s["train"].to_numpy()), 1, norm_stats(p, s["train"]))
    torch.manual_seed(0)
    hist = fit_fixed(LSTMVol(hidden=4), ds, 1e-3, 42, 3)
    assert list(hist["epoch"]) == [1, 2, 3] and hist.attrs["best_epoch"] == 3


def test_task_end_to_end_and_resume(tmp_path):
    from src.robust_lstm import run_task
    p = rb.build_panel(_toy_panel(), ["A", "B"], "parkinson")
    p.to_pickle(tmp_path / "p.pkl")
    cfg = {"hidden": 4, "lr": 1e-3, "dropout": 0.0}
    opts = {"panels": {"parkinson": tmp_path / "p.pkl"}, "main_out": tmp_path, "max_epochs": 1}
    r1 = run_task((("parkinson", 1, 2009, 42, cfg), tmp_path, opts))
    r2 = run_task((("parkinson", 1, 2009, 42, cfg), tmp_path, opts))
    assert r1[4].startswith("done") and r2[4].startswith("skipped")
    d = pd.read_csv(tmp_path / "lstm_parkinson_u4-lr0.001-d0_h1_2009_seed42.csv.gz")
    assert set(d["part"]) == {"val", "test"} and (d["window"] == 22).all() and (d["protocol"] == "2026-12-05-robustness").all()
    assert np.allclose(d["f"], d["c"] * np.exp(d["yhat"]))

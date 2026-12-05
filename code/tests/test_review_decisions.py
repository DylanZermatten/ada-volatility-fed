"""Decisions Q16-Q20 of 2026-12-02 (dated note docs/plan-change-2026-12-02-review.md).

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request (8-point brief).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ensemble import aggregate_seeds  # noqa: E402

T = pd.Timestamp


def _seeds_frame():
    rows = []
    for s, c, d in ((42, 1.2, 0.0), (43, 1.1, 0.1), (44, 1.3, -0.2)):
        for t, day in enumerate(["2008-01-02", "2008-01-03"]):
            rows.append({"spec": "base", "h": 1, "test_year": 2008, "ticker": "A", "date": T(day),
                         "seed": s, "y": -9.0 + t, "yhat": -9.0 + d, "c": c})
    return pd.DataFrame(rows)


def test_q16_mean_of_seed_variances():
    df = _seeds_frame()
    out = aggregate_seeds(df)
    want = np.mean([1.2 * np.exp(-9.0), 1.1 * np.exp(-8.9), 1.3 * np.exp(-9.2)])
    assert len(out) == 2 and out["f"].iloc[0] == pytest.approx(want)
    assert out["f"].iloc[0] != pytest.approx(np.exp(np.mean([-9.0, -8.9, -9.2])) * np.mean([1.2, 1.1, 1.3]))


@pytest.mark.parametrize("break_it", ["missing", "extra", "duplicate", "target", "nan_target", "nan_key", "inf_yhat"])
def test_q16_inconsistent_seeds_raise(break_it):
    df = _seeds_frame()
    if break_it == "missing":
        df = df[~((df["seed"] == 44) & (df["date"] == T("2008-01-03")))]
    elif break_it == "extra":
        df = pd.concat([df, df[df["seed"] == 44].assign(seed=45)])
    elif break_it == "duplicate":
        df = pd.concat([df, df.iloc[[0]]])
    elif break_it == "target":
        df.loc[df.index[0], "y"] += 1e-9
    elif break_it == "nan_target":                          # review of 2.12, 23:03: [NaN, -8, -8] gave -8
        k = df["date"] == T("2008-01-02")
        df.loc[k, "y"] = [np.nan, -8.0, -8.0]
    elif break_it == "nan_key":
        df.loc[df.index[0], "ticker"] = None
    else:
        df.loc[df.index[0], "yhat"] = np.inf
    with pytest.raises(ValueError):
        aggregate_seeds(df)


def test_q12_tuning_score_is_mean_of_individual_qlikes():
    from src.tuning import config_score, val_qlike
    v = {s: pd.DataFrame({"date": pd.to_datetime(["2007-01-02"] * 3 + ["2007-01-03"]), "y": [-9.0, -8.0, -10.0, -7.0],
                          "yhat": [-9.0 + d] * 4, "c": c}) for s, c, d in ((42, 1.0, 0.0), (43, 1.2, 0.3), (44, 0.9, -0.1))}
    per, mean = config_score(v)
    assert mean == pytest.approx(np.mean([val_qlike(x, float(x["c"].iloc[0])) for x in v.values()]))
    assert set(per) == {42, 43, 44}


# ---------------------------------------------------------------- Q17: constant Fed channel held fixed
def _small_panel(seed=3):
    from src.volatility import har_features, targets
    dates = pd.bdate_range("2005-01-03", "2009-12-31")
    rng = np.random.default_rng(seed)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B")], ignore_index=True)
    p = p.join(targets(p)).join(har_features(p))
    p["fomc_next_1"] = (rng.random(len(p)) < 0.05).astype(float)       # varies in training
    p["sep_next_1"] = np.where(p["date"].dt.year >= 2009, (rng.random(len(p)) < 0.05).astype(float), 0.0)
    return p


def test_q17_constant_channel_detected_and_neutralised():
    import torch
    from src.models import LSTMVol, WindowDataset, fed_channel_stats, predict
    from src.splits import norm_stats, window_split
    p = _small_panel()
    s = window_split(p, 1, 2009)
    extra = ["fomc_next_1", "sep_next_1"]
    fs = fed_channel_stats(p, s["train"], extra)
    assert fs["sep_next_1"]["const"] == 0.0 and fs["fomc_next_1"]["const"] is None
    st, rows = norm_stats(p, s["train"]), np.flatnonzero(s["test"])
    torch.manual_seed(0)
    m = LSTMVol(hidden=4, input_size=3)
    act = p.assign(sep_next_1=1.0)                                      # artificial activation everywhere
    base = predict(m, WindowDataset(p, rows, 1, st, extra, fs))
    np.testing.assert_array_equal(predict(m, WindowDataset(act, rows, 1, st, extra, fs)), base)   # no effect
    unfrozen = {**fs, "sep_next_1": {**fs["sep_next_1"], "const": None}}
    assert not np.allclose(predict(m, WindowDataset(act, rows, 1, st, extra, unfrozen)), base)      # would act
    flip = p.assign(fomc_next_1=1.0 - p["fomc_next_1"])                 # the varying channel stays usable
    assert not np.allclose(predict(m, WindowDataset(flip, rows, 1, st, extra, fs)), base)


def test_q17_channel_varying_in_training_windows_is_not_frozen():
    from src.models import fed_channel_stats
    from src.splits import window_split
    p = _small_panel()
    s = window_split(p, 1, 2009)
    first = p.loc[s["train"], "date"].min()
    q = p.assign(sep_next_1=0.0)
    q.loc[(q["ticker"] == "A") & (q["date"] < first), "sep_next_1"] = 1.0   # inside the first windows only
    assert fed_channel_stats(q, s["train"], ["sep_next_1"])["sep_next_1"]["const"] is None


# ---------------------------------------------------------------- Q18: scale of sep_rev frozen per fold
@pytest.fixture(scope="module")
def real_dates_panel():
    from src.config import RAW
    from src.volatility import har_features, targets
    d = pd.read_csv(RAW / "prices_all.csv.gz", usecols=["date"], parse_dates=["date"])   # versioned raw data (P-051)
    dates = np.sort(d["date"].unique())
    dates = dates[(dates >= np.datetime64("2007-01-01")) & (dates <= np.datetime64("2016-12-31"))]
    rng = np.random.default_rng(4)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B")], ignore_index=True)
    return p.join(targets(p)).join(har_features(p))


def test_q18_last_origin_2016_h5(real_dates_panel):
    from src.run_parallel import prepare_fold
    from src import fed_features as ff
    p = real_dates_panel.assign(fomc_next_5=0.0, sep_next_5=0.0)
    _, s, *_ = prepare_fold(p, "calendar_sep", 5, 2016)
    assert s["sep_scale_last_origin"] == T("2014-12-16")
    revs = ff.revisions(ff.sep_grid())
    sd = ff.train_sd(revs, 2016, before=T("2014-12-17"))
    r2 = {k: v.copy() for k, v in revs.items()}
    for v in r2.values():
        v.loc[T("2014-12-17")] *= 10
    pd.testing.assert_series_equal(ff.train_sd(r2, 2016, before=T("2014-12-17")), sd)    # 17.12.2014 excluded
    r3 = {k: v.copy() for k, v in revs.items()}
    for v in r3.values():
        v.loc[T("2014-09-17")] *= 10
    assert not np.allclose(ff.train_sd(r3, 2016, before=T("2014-12-17")), sd)            # earlier SEP included


@pytest.mark.parametrize("pub", ["2014-12-17", "2015-06-17", "2015-12-16"])   # purge, validation, validation
def test_q18_training_inputs_unchanged_by_later_publications(real_dates_panel, pub):
    from src import fed_features as ff
    from src.models import WindowDataset
    from src.run_parallel import prepare_fold
    p = real_dates_panel.assign(fomc_next_5=0.0, sep_next_5=0.0)
    revs = ff.revisions(ff.sep_grid())
    r2 = {k: v.copy() for k, v in revs.items()}
    for v in r2.values():
        v.loc[T(pub)] = v.loc[T(pub)] * 10 + 1
    out = []
    for r in (revs, r2):
        q, s, st, fs, extra = prepare_fold(p, "calendar_sep", 5, 2016, revs=r)
        ds = WindowDataset(q, np.flatnonzero(s["train"]), 5, st, extra, fs)
        out.append((ds[np.arange(len(ds))][0].numpy(), fs["sep_rev"], q))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    assert not np.allclose(out[0][2]["sep_rev"], out[1][2]["sep_rev"])   # the change did reach sep_rev later on


# ---------------------------------------------------------------- Q19: early stopping on val_mse_z

def test_q19_standardised_and_raw_mse_rank_epochs_differently():
    import torch
    from src.models import fit, predict_z

    class Theta(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return self.t.expand(x.shape[0])

    class DS:
        def __init__(self, yz, sd):
            n = len(yz)
            self.rows, self.y = np.arange(n), np.asarray(yz, np.float32)
            self.sd, self.mu = np.asarray(sd, float), np.zeros(n)
            self.y_log = self.y * self.sd

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            idx = np.asarray(idx)
            return torch.zeros((*idx.shape, 22, 1)), torch.as_tensor(self.y[idx])

    tr = DS(np.full(64, 10.0), np.ones(64))                   # pushes theta upward at every epoch
    va = DS([0.5, 1.5] * 8, [10.0, 0.1] * 8)                  # z-MSE best near 1.0, raw MSE best near 0.5
    m = Theta()
    hist = fit(m, tr, va, lr=0.5, seed=0, max_epochs=6, patience=6)
    assert hist["val_mse_z"].idxmin() != hist["val_mse_log"].idxmin()            # rankings differ
    assert hist.attrs["best_epoch"] == hist.loc[hist["val_mse_z"].idxmin(), "epoch"]
    zv = predict_z(m, va)
    assert float(np.mean((zv - va.y) ** 2)) == pytest.approx(hist["val_mse_z"].min(), rel=1e-6)


# ---------------------------------------------------------------- point 7: reproduction and resume
CFG = {"hidden": 2, "lr": 1e-2, "dropout": 0.0}


@pytest.fixture()
def task_env(tmp_path):
    p = _small_panel()
    path = tmp_path / "panel.pkl"
    p.to_pickle(path)
    return tmp_path, {"panel": path, "max_epochs": 1}


def _run(env, seed=42, year=2009, tune=False):
    from src.run_parallel import run_task
    out, opts = env
    return run_task((("base", 1, year, seed, CFG, tune), out, opts))


def test_resume_reuses_only_a_valid_file(task_env):
    from src.run_parallel import task_path
    out, _ = task_env
    assert _run(task_env)[5].startswith("done")
    assert _run(task_env)[5].startswith("skipped")
    path = task_path(out, "base", 1, 2009, 42, CFG)
    d = pd.read_csv(path)
    d.assign(code_id="0000000000000000").to_csv(path, index=False, compression="gzip")       # stale output
    assert _run(task_env)[5].startswith("done")
    d = pd.read_csv(path)
    fake = d.assign(y=d["y"].sample(frac=1, random_state=0).to_numpy())                    # right length, wrong targets
    fake.to_csv(path, index=False, compression="gzip")
    assert _run(task_env)[5].startswith("done")
    d = pd.read_csv(path)
    d.assign(f=d["f"] * 1.01).to_csv(path, index=False, compression="gzip")               # f inconsistent with c, yhat
    assert _run(task_env)[5].startswith("done")
    d = pd.read_csv(path)
    d.assign(date=d["date"].iloc[::-1].to_numpy()).to_csv(path, index=False, compression="gzip")   # keys reordered
    assert _run(task_env)[5].startswith("done")
    assert not list(out.glob("*.lock")) and not list(out.glob("*.tmp"))


def test_two_simultaneous_requests_train_once(task_env):
    import multiprocessing as mp
    from src.run_parallel import run_task, task_path
    out, opts = task_env
    job = (("base", 1, 2009, 43, CFG, False), out, opts)
    with mp.get_context("spawn").Pool(2) as pool:
        res = pool.map(run_task, [job, job], chunksize=1)
    print("two simultaneous requests:", [r[5] for r in res])
    status = sorted(r[5].split(" ")[0].rstrip(",") for r in res)
    assert status == ["done", "skipped"]          # trained once; the other waits for the publication, revalidates
    assert task_path(out, "base", 1, 2009, 43, CFG).exists() and not list(out.glob("*.lock"))


def test_stale_lock_of_dead_process_is_taken_over(task_env):
    from src.run_parallel import task_path
    out, _ = task_env
    lock = task_path(out, "base", 1, 2009, 44, CFG).with_name(task_path(out, "base", 1, 2009, 44, CFG).name + ".lock")
    lock.write_text("999999")                                       # no such process
    assert _run(task_env, seed=44)[5].startswith("done")


def test_tuning_on_panel_cut_at_end_2007(task_env, tmp_path):
    from src.run_parallel import task_path, tuning_panel
    out, opts = task_env
    cut = tuning_panel(opts["panel"], out)
    p = pd.read_pickle(cut)
    assert p["date"].max() <= T("2007-12-31") and p["y5"].isna().groupby(p["ticker"]).sum().eq(5).all()
    r = _run((out, {**opts, "panel": cut}), year=2008, tune=True)
    assert r[5].startswith("done")
    d = pd.read_csv(task_path(out, "base", 1, 2008, 42, CFG, tune=True), parse_dates=["date"])
    assert set(d["part"]) == {"val"} and d["date"].max() <= T("2007-12-31")


def test_time_journal_keeps_every_line_with_concurrent_writers(tmp_path):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(_write_time, [(tmp_path, i) for i in range(12)])
    d = pd.read_csv(tmp_path / "lstm_compute_time.csv", comment="#")
    assert sorted(d["run"]) == sorted(f"run {i}" for i in range(12))


def _write_time(args):
    from src.run_parallel import record_time
    tables, i = args
    record_time(f"run {i}", CFG, (1,), [("base", 1, 2009, 42, "x", "done", 1.0, "none")], 1.0, 1, tables)


# ---------------------------------------------------------------- review of 2.12, 23:03, points 5 and 6
def test_reduced_run_cannot_write_to_production_folders(tmp_path):
    from src.config import FORECASTS, TABLES
    from src.launch_lstm import parse
    before = {d: sorted(p.name for p in d.iterdir()) for d in (FORECASTS, TABLES)}
    for argv in (["--smoke-tickers", "3"], ["--years-limit", "1", "--out", str(tmp_path)],
                 ["--max-epochs", "1", "--tables", str(tmp_path)]):
        with pytest.raises(SystemExit):
            parse(argv)
    a = parse(["--smoke-tickers", "3", "--out", str(tmp_path / "f"), "--tables", str(tmp_path / "t")])
    assert a.smoke_tickers == 3
    assert {d: sorted(p.name for p in d.iterdir()) for d in (FORECASTS, TABLES)} == before


def _tune_launcher(args):
    from src.run_parallel import tune
    out, panel, tables = args
    tune(2, out, {"panel": panel, "max_epochs": 1}, tables)


def test_two_simultaneous_tunings_agree(tmp_path):
    """Two launchers tune on the same folder at the same time: each candidate is trained once, and both score
    only published, revalidated files, so both tuning tables are identical."""
    import multiprocessing as mp
    from src.volatility import har_features, targets
    dates = pd.bdate_range("2004-01-02", "2008-03-31")
    rng = np.random.default_rng(8)
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "gk": np.exp(rng.normal(-8, 1, len(dates)))})
                   for t in ("A", "B")], ignore_index=True)
    p = p.join(targets(p)).join(har_features(p))
    panel, out = tmp_path / "panel.pkl", tmp_path / "out"
    out.mkdir()
    p.to_pickle(panel)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_tune_launcher, args=((out, panel, tmp_path / f"t{i}"),)) for i in (1, 2)]
    for i, pr in enumerate(procs):
        (tmp_path / f"t{i + 1}").mkdir()
        pr.start()
    for pr in procs:
        pr.join(300)
        assert pr.exitcode == 0
    t1, t2 = (pd.read_csv(tmp_path / f"t{i}" / "lstm_tuning.csv", comment="#") for i in (1, 2))
    cols = ["step", "h", "config", "val_qlike_2007", "seed42", "seed43", "seed44", "retained"]
    pd.testing.assert_frame_equal(t1[cols], t2[cols])
    assert len(list(out.glob("lstm_tune_*.csv.gz"))) == 24 and not list(out.glob("*.lock")) and not list(out.glob("*.tmp"))


def test_q17_channel_constant_at_one_is_held_at_one():
    """Q17a says 'impose zero' for sep_next_h always 0 in training (the only real case, 2008). The code holds a
    constant channel at its training value; this test covers the other value: constant 1 in training."""
    import torch
    from src.models import LSTMVol, WindowDataset, fed_channel_stats, predict
    from src.splits import norm_stats, window_split
    p = _small_panel().assign(sep_next_1=1.0)
    s = window_split(p, 1, 2009)
    extra = ["fomc_next_1", "sep_next_1"]
    fs = fed_channel_stats(p, s["train"], extra)
    assert fs["sep_next_1"]["const"] == 1.0
    st, rows = norm_stats(p, s["train"]), np.flatnonzero(s["test"])
    torch.manual_seed(0)
    m = LSTMVol(hidden=4, input_size=3)
    base = predict(m, WindowDataset(p, rows, 1, st, extra, fs))
    np.testing.assert_array_equal(predict(m, WindowDataset(p.assign(sep_next_1=0.0), rows, 1, st, extra, fs)), base)

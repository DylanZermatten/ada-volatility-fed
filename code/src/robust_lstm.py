"""LSTM tasks of the robustness checks R1-R5 (decisions Q26a-Q32a, docs/plan-change-2026-12-05-robustness.md).

Origin: written by Claude Code (Anthropic) on 2026-12-05 at Dylan Zermatten's request. A task is
(variant, h, test_year, seed): base LSTM, configuration of the main run (Q27a), 3 seeds, test 2008-2026.
R5 trains without early stopping for the best_epoch of the matching main task (Q29a). Same resume rules as
src/run_parallel.py (locks, revalidation of protocol, code, data, task, keys and targets). Usage, from code/:
    nohup caffeinate -is python -m src.robust_lstm --procs 3 > ../outputs/logs/robustness.log 2>&1 &
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FORECASTS, LSTM_SEEDS, MAX_EPOCHS, PROCESSED, RAW, ROOT, TABLES  # noqa: E402
from .robustness import ROBUST, VARIANTS, build_panel, drawn_tickers, variant_split, window_of  # noqa: E402
from .run_parallel import TRAINING_CODE, _lock, data_id, task_path, valid_output  # noqa: E402
from .tuning import tag  # noqa: E402

PROTOCOL = "2026-12-05-robustness"
_CACHE = {}


def code_id() -> str:
    h = hashlib.sha256()
    for m in TRAINING_CODE + ("robustness", "robust_lstm"):
        p = ROOT / "code" / "src" / f"{m}.py"
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def panel_path(variant: str, folder: Path = ROBUST) -> Path:
    return {"parkinson": Path(folder) / "panel_parkinson.pkl", "stocks": Path(folder) / "panel_stocks.pkl"}.get(
        variant, PROCESSED / "panel_gk.pkl")


def make_panels(folder: Path = ROBUST) -> None:
    """Panels of R1 (same 100 stocks, Parkinson) and R3 (100 drawn stocks, Garman-Klass); rebuilt each launch,
    written atomically (identical values give the same data_id, so valid tasks are reused)."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW / "prices_all.csv.gz", parse_dates=["date"])
    main = sorted(pd.read_csv(RAW / "universe.csv")["ticker"])
    drawn = drawn_tickers(pd.read_csv(RAW / "data_quality.csv"))
    for variant, tick, est in (("parkinson", main, "parkinson"), ("stocks", drawn, "gk")):
        p = build_panel(raw, tick, est)
        assert len(p) == 100 * 6249 and p["ticker"].nunique() == 100
        tmp = panel_path(variant, folder).with_suffix(f".{os.getpid()}.tmp")
        p.to_pickle(tmp)
        os.replace(tmp, panel_path(variant, folder))


def main_best_epoch(cfg: dict, h: int, year: int, seed: int, main_out: Path = FORECASTS) -> int:
    d = pd.read_csv(task_path(main_out, "base", h, year, seed, cfg), usecols=["best_epoch", "protocol"], nrows=5)
    assert d["protocol"].iloc[0] == "2026-12-02-review"
    return int(d["best_epoch"].iloc[0])


def fit_fixed(model, ds, lr: float, seed: int, epochs: int) -> pd.DataFrame:
    """Q29a: Adam on train_mse_z for exactly `epochs` epochs (same shuffling seeds as models.fit), no validation."""
    import torch
    from .models import loader
    opt, mse, hist = torch.optim.Adam(model.parameters(), lr=lr), torch.nn.MSELoss(), []
    for epoch in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y in loader(ds, shuffle=True, seed=seed + epoch):
            opt.zero_grad()
            loss = mse(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        hist.append({"epoch": epoch, "train_mse_z": tot / len(ds), "val_mse_z": np.nan})
    hist = pd.DataFrame(hist)
    hist.attrs["best_epoch"] = epochs
    return hist


def run_task(args) -> tuple:
    (variant, h, year, seed, cfg), out, opts = args
    path = Path(out) / f"lstm_{variant}_{tag(cfg)}_h{h}_{year}_seed{seed}.csv.gz"
    import torch
    from .config import set_seeds
    from .evaluation import metadata
    from .losses import to_variance
    from .models import LSTMVol, WindowDataset, fit, predict, train_bias_constant
    from .splits import norm_stats
    key = str(opts["panels"][variant])
    if key not in _CACHE:
        p = pd.read_pickle(key)
        _CACHE[key] = (p, data_id(p), code_id())
    panel, did, cid = _CACHE[key]
    w = window_of(variant)
    s = variant_split(panel, h, year, variant)
    parts = ("test",) if variant == "full" else ("val", "test")
    rows = {k: np.flatnonzero(s[k].to_numpy()) for k in ("train",) + parts}
    keys = pd.concat([pd.DataFrame({"part": k, "ticker": panel["ticker"].to_numpy()[rows[k]], "date": panel["date"].to_numpy()[rows[k]],
                                    "y": panel[f"y{h}"].to_numpy()[rows[k]]}) for k in parts], ignore_index=True)
    fixed = main_best_epoch(cfg, h, year, seed, opts["main_out"]) if variant == "full" else 0
    expect = {"variant": variant, "config": tag(cfg), "seed": seed, "h": h, "test_year": year, "window": w,
              "max_epochs": opts["max_epochs"], "fixed_epochs": fixed, "protocol": PROTOCOL, "code_id": cid, "data_id": did}
    while (lock := _lock(path)) is None:
        time.sleep(2.0)
    try:
        if valid_output(path, expect, keys):
            return (variant, h, year, seed, "skipped (valid saved file)", 0.0)
        t0 = time.perf_counter()
        set_seeds(seed)
        torch.set_num_threads(1)
        stats = norm_stats(panel, s["train"], window=w)
        ds = {k: WindowDataset(panel, rows[k], h, stats, window=w) for k in rows}
        model = LSTMVol(hidden=cfg["hidden"], dropout=cfg["dropout"], input_size=1)
        hist = (fit_fixed(model, ds["train"], cfg["lr"], seed, fixed) if fixed else
                fit(model, ds["train"], ds["val"], lr=cfg["lr"], seed=seed, max_epochs=opts["max_epochs"]))
        c = train_bias_constant(model, ds["train"])
        yhat = np.concatenate([predict(model, ds[k]) for k in parts])
        meta = metadata()
        df = keys.assign(yhat=yhat, c=c, f=to_variance(yhat, c), epochs=len(hist), best_epoch=hist.attrs["best_epoch"],
                         **expect, commit=meta["commit"], created=meta["created"])
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, path)
        return (variant, h, year, seed, f"done, {len(hist)} epochs", time.perf_counter() - t0)
    finally:
        lock.unlink(missing_ok=True)


def configs(tables: Path = TABLES) -> dict:
    """Q27a: the configuration retained by the main tuning, per horizon (parsed from its tag, checked)."""
    t = pd.read_csv(Path(tables) / "lstm_tuning.csv", comment="#")
    out = {}
    for h in (1, 5):
        tg = t[(t["h"] == h) & t["retained"]]["config"].item()
        u, lr, d = tg.split("-")
        out[h] = {"hidden": int(u[1:]), "lr": float(lr[2:]), "dropout": float(d[1:])}
        assert tag(out[h]) == tg, (tag(out[h]), tg)
    return out


def tasks(variants, cfgs: dict, years=range(2008, 2027)) -> list:
    return [(v, h, y, s, cfgs[h]) for v in variants for h in (1, 5) for y in years for s in LSTM_SEEDS]


def run(variants, procs: int, out: Path = ROBUST, opts: dict | None = None, years=range(2008, 2027)) -> list:
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(t, out, opts) for t in tasks(variants, configs(), years)]
    res, t0 = [], time.perf_counter()
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(run_task, jobs, chunksize=1):
            res.append(r)
            print(f"[{time.strftime('%H:%M:%S')}] {len(res)}/{len(jobs)} {r[0]} h={r[1]} {r[2]} seed={r[3]}: {r[4]} ({r[5]:.0f} s)", flush=True)
    print(f"wall time: {time.perf_counter() - t0:.0f} s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    make_panels()
    run(a.variants, a.procs, ROBUST, {"panels": {v: panel_path(v) for v in VARIANTS}, "main_out": FORECASTS,
                                      "max_epochs": MAX_EPOCHS})

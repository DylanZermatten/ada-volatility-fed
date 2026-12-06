"""Run LSTM training tasks, a few processes at a time, with a checked resume; tuning, then grids.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request ("3 processes in
parallel, 1 thread each, under caffeinate; save each task; skip saved ones"); rewritten on 2026-12-02 after
the review (decisions Q16-Q20, dated note docs/plan-change-2026-12-02-review.md): Fed channels constant in
training held fixed (Q17a), sep_rev scale per fold (Q18a), early stopping on val_mse_z (Q19a), tuning on a
panel cut at 31.12.2007, resume checked against protocol, code, data, task, keys and targets, one lock per task.
A task is (spec, h, test_year, seed, config). Each process uses 1 PyTorch thread, so parallel and single runs
give the same numbers. Entry point: python -m src.launch_lstm (see README).
"""
import fcntl
import hashlib
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FORECASTS, LSTM_SEEDS, MAX_EPOCHS, PROCESSED, RAW, ROOT, TABLES, sha256  # noqa: E402
from .tuning import CONFIG_A, STEPS, config_score, step_configs, tag  # noqa: E402

PROTOCOL = "2026-12-02-review"                  # dated note docs/plan-change-2026-12-02-review.md
LOGS = ROOT / "outputs" / "logs"
REV_START = pd.Timestamp("2008-02-20")
REV_SPECS = ("calendar08", "calendar_sep")      # revision comparison, test 2016-2026 (decision Q14a)
_CACHE = {}
LOCK_WAIT = 2.0                                  # seconds between two looks at a task locked by another launcher


def features(spec: str, h: int) -> list:
    """Fed channels of each specification (Q13a)."""
    return {"base": [], "calendar": [f"fomc_next_{h}", f"sep_next_{h}"], "calendar08": [f"fomc_next_{h}", f"sep_next_{h}"],
            "calendar_sep": [f"fomc_next_{h}", f"sep_next_{h}", "sep_rev"]}[spec]


def training_mask(panel: pd.DataFrame, s: dict, spec: str) -> pd.Series:
    """Weights sample: window_split train rows; origins from 2008-02-20 for the revision comparison (Q14a)."""
    return s["train"] & (panel["date"] >= REV_START) if spec in REV_SPECS else s["train"]


TRAINING_CODE = ("config", "evaluation", "fed_features", "launch_lstm", "losses", "models", "run_parallel",
                 "splits", "tuning", "volatility")    # every module a training task runs; evaluation-only modules excluded


def code_id() -> str:
    """Hash of the training modules: an output made by other training code is never reused."""
    h = hashlib.sha256()
    for p in [ROOT / "code" / "src" / f"{m}.py" for m in TRAINING_CODE]:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def data_id(panel: pd.DataFrame) -> str:
    """Hash of the panel values and of the raw SEP files (sep_rev is built from them)."""
    h = hashlib.sha256(pd.util.hash_pandas_object(panel, index=False).to_numpy().tobytes())
    for s in ("unemp", "gdp", "pce", "core_pce"):
        h.update(sha256(RAW / f"sep_{s}.csv").encode())
    h.update(sha256(RAW / "sep_manual_2015-12-16.csv").encode())
    return h.hexdigest()[:16]


def load(panel_path) -> tuple:
    key = str(panel_path)
    if key not in _CACHE:
        p = pd.read_pickle(panel_path)
        _CACHE[key] = (p, data_id(p), code_id())
    return _CACHE[key]


def prepare_fold(panel, spec, h, year, revs=None, tune=False) -> tuple:
    """Split, Fed channels (sep_rev of the fold, Q18a), normalisation and channel statistics, training only."""
    from . import fed_features as ff
    from .models import fed_channel_stats
    from .splits import norm_stats, window_split
    extra = features(spec, h)
    s = window_split(panel, h, year, require_test=not tune)
    s["train"] = training_mask(panel, s, spec)
    if "sep_rev" in extra:
        last = panel.loc[s["train"], "date"].max()
        x = ff.sep_rev_lstm(np.sort(panel["date"].unique()), last, revs)
        panel = panel.assign(sep_rev=panel["date"].map(x).to_numpy())
        s["sep_scale_last_origin"] = last
    return panel, s, norm_stats(panel, s["train"]), fed_channel_stats(panel, s["train"], extra), extra


def task_path(out: Path, spec: str, h: int, year: int, seed: int, cfg: dict, tune: bool = False) -> Path:
    return Path(out) / f"lstm_{'tune_' if tune else ''}{spec}_{tag(cfg)}_h{h}_{year}_seed{seed}.csv.gz"


def valid_output(path: Path, expect: dict, keys: pd.DataFrame) -> bool:
    """Reuse a saved task only if protocol, code, data, task parameters, partitions, keys and targets are
    those expected now, every value is finite, f > 0 and f = c exp(yhat)."""
    try:
        d = pd.read_csv(path, parse_dates=["date"])
    except Exception:                           # missing, empty or truncated file: train again
        return False
    if not set(expect) | {"part", "ticker", "date", "y", "yhat", "c", "f"} <= set(d.columns) or len(d) != len(keys):
        return False
    if any(d[k].nunique() != 1 or str(d[k].iloc[0]) != str(v) for k, v in expect.items()):
        return False
    if not (d[["part", "ticker", "date"]].to_numpy() == keys[["part", "ticker", "date"]].to_numpy()).all():
        return False
    num = d[["y", "yhat", "c", "f"]].to_numpy(float)
    return bool(np.isfinite(num).all() and np.allclose(d["y"], keys["y"], rtol=0, atol=1e-12)
                and (d["f"] > 0).all() and d["c"].nunique() == 1
                and np.allclose(d["f"], d["c"] * np.exp(d["yhat"]), rtol=1e-9, atol=0))


def _lock(path: Path):
    """Exclusive lock file per task; a lock left by a dead process is taken over. None if another live
    launcher holds it."""
    lock = path.with_name(path.name + ".lock")
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                pid = int(lock.read_text() or 0)
                os.kill(pid, 0)
                return None                      # held by a live process
            except (ProcessLookupError, ValueError, FileNotFoundError):
                lock.unlink(missing_ok=True)     # stale lock: dead process
            except PermissionError:
                return None
    return None


def run_task(args) -> tuple:
    """Train one model and save validation (and, for grid tasks, test) forecasts; reuse a valid saved file."""
    (spec, h, year, seed, cfg, tune), out, opts = args
    path = task_path(out, spec, h, year, seed, cfg, tune)
    import torch
    from .config import set_seeds
    from .evaluation import metadata
    from .losses import to_variance
    from .models import LSTMVol, WindowDataset, fit, predict, train_bias_constant
    panel0, did, cid = load(opts["panel"])
    panel, s, stats, fstats, extra = prepare_fold(panel0, spec, h, year, tune=tune)
    parts_kept = ("val",) if tune else ("val", "test")
    rows = {k: np.flatnonzero(s[k].to_numpy()) for k in ("train",) + parts_kept}
    keys = pd.concat([pd.DataFrame({"part": k, "ticker": panel["ticker"].to_numpy()[rows[k]],
                                    "date": panel["date"].to_numpy()[rows[k]], "y": panel[f"y{h}"].to_numpy()[rows[k]]})
                      for k in parts_kept], ignore_index=True)
    frozen = " ".join(c for c in extra if fstats[c]["const"] is not None) or "none"
    expect = {"spec": spec, "config": tag(cfg), "seed": seed, "h": h, "test_year": year, "max_epochs": opts["max_epochs"],
              "protocol": PROTOCOL, "code_id": cid, "data_id": did, "frozen_channels": frozen}
    waited = 0.0
    while (lock := _lock(path)) is None:        # another launcher trains this task: wait for its publication,
        time.sleep(LOCK_WAIT)                     # then revalidate below (review of 2.12, 23:03, point 6)
        waited += LOCK_WAIT
    try:
        if valid_output(path, expect, keys):
            return (spec, h, year, seed, tag(cfg), "skipped (valid saved file" + (f", after waiting {waited:.0f} s)" if waited else ")"), 0.0, frozen)
        t0 = time.perf_counter()
        set_seeds(seed)
        torch.set_num_threads(1)
        ds = {k: WindowDataset(panel, rows[k], h, stats, extra, fstats) for k in rows}
        model = LSTMVol(hidden=cfg["hidden"], dropout=cfg["dropout"], input_size=1 + len(extra))
        hist = fit(model, ds["train"], ds["val"], lr=cfg["lr"], seed=seed, max_epochs=opts["max_epochs"])
        c = train_bias_constant(model, ds["train"])     # this seed's training rows only (P-004, Q16a)
        yhat = np.concatenate([predict(model, ds[k]) for k in parts_kept])
        meta = metadata()
        df = keys.assign(yhat=yhat, c=c, f=to_variance(yhat, c), epochs=len(hist), best_epoch=hist.attrs["best_epoch"],
                         val_mse_z=hist["val_mse_z"].min(), **expect, commit=meta["commit"], created=meta["created"])
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, path)                   # atomic publication, under the task lock
        return (spec, h, year, seed, tag(cfg), f"done, {len(hist)} epochs", time.perf_counter() - t0, frozen)
    finally:
        lock.unlink(missing_ok=True)


def run_all(tasks: list, out: Path, opts: dict, procs: int = 3) -> list:
    """Run tasks with `procs` processes; one progress line per finished task (frozen Fed channels logged)."""
    Path(out).mkdir(parents=True, exist_ok=True)
    jobs, res = [(t, out, opts) for t in tasks], []
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(run_task, jobs, chunksize=1):
            res.append(r)
            print(f"[{time.strftime('%H:%M:%S')}] {len(res)}/{len(jobs)} {r[0]} {r[4]} h={r[1]} {r[2]} seed={r[3]}: "
                  f"{r[5]} ({r[6]:.0f} s); constant Fed channels held fixed: {r[7]}", flush=True)
    return res


def tuning_panel(src, out: Path) -> Path:
    """Panel physically cut at 31.12.2007, targets and HAR features recomputed: tuning sees no 2008 data."""
    from .volatility import har_features, targets
    p = pd.read_pickle(src)
    p = p.loc[p["date"] <= "2007-12-31", ["ticker", "date", "gk"]].reset_index(drop=True)
    p = p.join(targets(p)).join(har_features(p))
    path = Path(out) / "panel_until_2007.pkl"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    p.to_pickle(tmp)
    os.replace(tmp, path)                        # atomic: a concurrent launcher never reads a half-written file
    return path


def tune(procs: int, out: Path, opts: dict, tables: Path = TABLES) -> dict:
    """Q12 on the first window, per horizon, one variable at a time; returns the best config per h."""
    from .evaluation import write_csv
    topts = {**opts, "panel": tuning_panel(opts["panel"], out)}
    best, rows = {1: CONFIG_A, 5: CONFIG_A}, []
    for step in sorted(STEPS):
        cands = {h: step_configs(step, best[h]) for h in (1, 5)}
        res = run_all([("base", h, 2008, s, cfg, True) for h in (1, 5) for cfg in cands[h] for s in LSTM_SEEDS], out, topts, procs)
        bad = [r for r in res if not (r[5].startswith("done") or r[5].startswith("skipped"))]
        if bad:                                  # every candidate file is valid (trained or revalidated) before scoring
            raise RuntimeError(f"tuning tasks without a valid output: {bad}")
        for h in (1, 5):
            pool, scores = ([best[h]] if step > 1 else []) + cands[h], {}
            for cfg in pool:
                d = {s: pd.read_csv(task_path(out, "base", h, 2008, s, cfg, True), parse_dates=["date"]) for s in LSTM_SEEDS}
                per, scores[tag(cfg)] = config_score(d)
                rows.append({"step": step, "h": h, "config": tag(cfg), "val_qlike_2007": scores[tag(cfg)],
                             **{f"seed{s}": q for s, q in per.items()},
                             **{f"best_epoch_seed{s}": int(d[s]["best_epoch"].iloc[0]) for s in LSTM_SEEDS},
                             "protocol": d[42]["protocol"].iloc[0], "code_id": d[42]["code_id"].iloc[0],
                             "data_id": d[42]["data_id"].iloc[0], "max_epochs": opts["max_epochs"]})
            best[h] = min(pool, key=lambda c: scores[tag(c)])
            print(f"step {step}, h={h}: " + ", ".join(f"{k} {v:.6f}" for k, v in scores.items()) + f" -> {tag(best[h])}", flush=True)
    t = pd.DataFrame(rows).drop_duplicates(["h", "config"])
    t["retained"] = [r.config == tag(best[r.h]) for r in t.itertuples()]
    write_csv(t, Path(tables) / "lstm_tuning.csv", note="LSTM tuning, validation 2007 (panel cut at 31.12.2007), Q12 and Q19a")
    return best


def record_time(name: str, cfg: dict, horizons, res: list, wall: float, procs: int, tables: Path = TABLES) -> None:
    """Append the computing time of a run to tables/lstm_compute_time.csv under a file lock (no lost line)."""
    import platform
    from .evaluation import write_csv
    path = Path(tables) / "lstm_compute_time.csv"
    row = pd.DataFrame([{"run": name, "config": tag(cfg), "horizons": " ".join(map(str, horizons)), "tasks": len(res),
                         "trained": sum(r[5].startswith("done") for r in res), "skipped": sum(r[5].startswith("skipped") for r in res),
                         "waited": sum("after waiting" in r[5] for r in res), "wall_seconds": round(wall),
                         "task_seconds_sum": round(sum(r[6] for r in res)), "processes": procs, "protocol": PROTOCOL,
                         "machine": f"{platform.system()} {platform.machine()}, 1 PyTorch thread per process",
                         "finished": time.strftime("%Y-%m-%d %H:%M")}])
    with open(path.with_name(path.name + ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        old = pd.read_csv(path, comment="#") if path.exists() else pd.DataFrame()
        old = old.rename(columns={"busy": "waited"})   # name of the column before 2.12 (Codex review of 5.12, m6)
        write_csv(pd.concat([old, row], ignore_index=True), path, note="computing time of each LSTM run")
        fcntl.flock(lk, fcntl.LOCK_UN)


def default_opts() -> dict:
    return {"panel": PROCESSED / "panel_gk.pkl", "max_epochs": MAX_EPOCHS}


def grid(spec: str, cfg: dict, procs: int, out: Path = FORECASTS, horizons=(1, 5), years=None,
         opts: dict | None = None, tables: Path = TABLES) -> list:
    opts = opts or default_opts()
    years = years if years is not None else (range(2016, 2027) if spec in REV_SPECS else range(2008, 2027))
    t0 = time.perf_counter()
    res = run_all([(spec, h, y, s, cfg, False) for h in horizons for y in years for s in LSTM_SEEDS], out, opts, procs)
    record_time(f"grid {spec}", cfg, horizons, res, time.perf_counter() - t0, procs, tables)
    return res

"""Single LSTM launcher: tuning, then every grid with the configuration retained for each horizon.

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request (review of the LSTM
code); extended the same day (decisions Q16-Q20, docs/plan-change-2026-12-02-review.md): creates its folders
on a fresh tree, results folder and tables folder as options, reduced smoke run for the end-to-end check.
Decisions: one tuned configuration per horizon (Q15a), reused for the four specifications (Q19a); the
revision comparison (calendar08 vs calendar_sep) uses test years 2016-2026 and origins from 2008-02-20 (Q14a).
Reproduction, from code/ (Mac: nohup caffeinate -is ...):
    python -m src.launch_lstm --procs 3
Finished tasks are reused only if valid (resume); forecasts go to outputs/forecasts/, the tuning table and
the computing times to tables/.
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd

from .config import FORECASTS, MAX_EPOCHS, PROCESSED, ROOT, TABLES
from .run_parallel import LOGS, REV_SPECS, grid, tune
from .tuning import tag

SPECS = ("base", "calendar", "calendar08", "calendar_sep")


def plan(best: dict, specs=SPECS, years_limit: int = 0) -> list:
    """Grids to run: one per specification and horizon, with the configuration retained for that horizon."""
    jobs = []
    for spec in specs:
        years = list(range(2016, 2027) if spec in REV_SPECS else range(2008, 2027))
        for h in (1, 5):
            jobs.append({"spec": spec, "h": h, "config": best[h], "years": years[:years_limit] if years_limit else years})
    return jobs


def smoke_panel(n_tickers: int, out: Path) -> Path:
    """Reduced panel (first n tickers) for the end-to-end check only; never used for results."""
    p = pd.read_pickle(PROCESSED / "panel_gk.pkl")
    p = p[p["ticker"].isin(sorted(p["ticker"].unique())[:n_tickers])].reset_index(drop=True)
    path = out / f"panel_smoke_{n_tickers}.pkl"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    p.to_pickle(tmp)
    os.replace(tmp, path)
    return path


def check_args(a) -> None:
    """A reduced run (end-to-end check) must write outside the production folders (review of 2.12, point 5)."""
    reduced = a.smoke_tickers or a.years_limit or a.max_epochs != MAX_EPOCHS
    prod = {Path(FORECASTS).resolve(), Path(TABLES).resolve()}
    if reduced and ({Path(a.out).resolve(), Path(a.tables).resolve()} & prod):
        raise SystemExit("reduced run: give --out and --tables outside outputs/forecasts and tables/")


def run_plan(best: dict, procs: int, out: Path, opts: dict, tables: Path, specs=SPECS, years_limit: int = 0) -> None:
    for job in plan(best, specs, years_limit):
        print(f"[{time.strftime('%H:%M:%S')}] grid {job['spec']} h={job['h']} {tag(job['config'])}", flush=True)
        grid(job["spec"], job["config"], procs, out, (job["h"],), job["years"], opts, tables)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--specs", nargs="+", default=list(SPECS))
    ap.add_argument("--out", type=Path, default=FORECASTS)
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--smoke-tickers", type=int, default=0, help="end-to-end check only: first n tickers")
    ap.add_argument("--years-limit", type=int, default=0, help="end-to-end check only: first k test years")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    a = ap.parse_args(argv)
    check_args(a)
    return a


if __name__ == "__main__":
    a = parse()
    for d in (a.out, a.tables, LOGS, ROOT / "figures"):
        Path(d).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    opts = {"panel": smoke_panel(a.smoke_tickers, a.out) if a.smoke_tickers else PROCESSED / "panel_gk.pkl",
            "max_epochs": a.max_epochs}
    best = tune(a.procs, a.out, opts, a.tables)
    print("retained: " + ", ".join(f"h={h} {tag(c)}" for h, c in best.items()), flush=True)
    run_plan(best, a.procs, a.out, opts, a.tables, a.specs, a.years_limit)
    print(f"wall time: {time.perf_counter() - t0:.0f} s", flush=True)

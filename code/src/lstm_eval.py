"""Evaluation of the LSTM grids: inventory of the 360 tasks, provenance, mean of the seeds, alignment with the
expected test keys, test losses, DM tests T1-T4 recomputed from the forecasts with Holm per loss family,
sensitivity without floored days (B6), exploratory Fed pairs of B5.

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request (point 8 of the brief of
10:49; decisions Q7a, Q16a); corrected the same day after the review of 23:03 (T3/T4 recomputed, strict Holm
families, expected keys from the panel, provenance of every file, pair outside B5 withdrawn, B6 for T1-T4).
Not a training module (excluded from run_parallel.code_id). Usage, from code/: python -m src.lstm_eval
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FORECASTS, LSTM_SEEDS, MAX_EPOCHS, PROCESSED, TABLES
from .ensemble import aggregate_seeds
from .evaluation import add_losses, dm_pair, floored_target, holm, write_csv
from .launch_lstm import SPECS
from .run_parallel import PROTOCOL, REV_SPECS, data_id, tuning_panel

TESTS = ["T1", "T2", "T3", "T4"]


def years_of(spec: str) -> range:
    return range(2016, 2027) if spec in REV_SPECS else range(2008, 2027)


def inventory(out: Path, configs: dict) -> pd.DataFrame:
    """One row per expected grid task (360) with its exact path; nothing else is read later."""
    rows = [{"spec": spec, "h": h, "test_year": y, "seed": s, "config": configs[h],
             "path": Path(out) / f"lstm_{spec}_{configs[h]}_h{h}_{y}_seed{s}.csv.gz"}
            for spec in SPECS for h in (1, 5) for y in years_of(spec) for s in LSTM_SEEDS]
    inv = pd.DataFrame(rows)
    inv["present"] = [p.exists() for p in inv["path"]]
    return inv


GRID_COLS = ["spec", "h", "test_year", "seed", "part", "ticker", "date", "y", "yhat", "c", "f", "code_id", "data_id",
             "frozen_channels"]


def load_grid(inv: pd.DataFrame, parts=("test",)) -> pd.DataFrame:
    """Read exactly the inventory paths; every file must carry its own task parameters and one provenance.

    Memory (Codex review of 5.12, B4): each file is checked whole, then only the rows of `parts` and the columns
    GRID_COLS are kept, text columns as categories, so the 360 files (about 18 million rows with validation) fit
    in the 4 GB of Nuvolos; the test rows of the grid are about 9 million."""
    pieces = []
    for r in inv.itertuples():
        d = pd.read_csv(r.path, parse_dates=["date"])
        want = {"spec": r.spec, "h": r.h, "test_year": r.test_year, "seed": r.seed, "config": r.config,
                "protocol": PROTOCOL, "max_epochs": MAX_EPOCHS}
        for k, v in want.items():
            if d[k].nunique() != 1 or str(d[k].iloc[0]) != str(v):
                raise ValueError(f"{r.path.name}: {k} = {d[k].unique()[:3]}, expected {v}")
        for k in ("code_id", "data_id", "frozen_channels", "c"):
            if d[k].nunique() != 1:
                raise ValueError(f"{r.path.name}: several values of {k}")
        if set(d["part"]) != {"val", "test"}:
            raise ValueError(f"{r.path.name}: parts {set(d['part'])}")
        d = d.loc[d["part"].isin(parts), GRID_COLS]
        for k in ("spec", "part", "ticker", "code_id", "data_id", "frozen_channels"):
            d[k] = d[k].astype(str).astype("category")
        for k in ("h", "test_year", "seed"):
            d[k] = d[k].astype("int16")
        pieces.append(d)
    out = pd.concat(pieces, ignore_index=True)       # categories differ across files: text columns become object
    return out.astype({k: "category" for k in ("spec", "part", "ticker", "code_id", "data_id", "frozen_channels")})


def plain(g: pd.DataFrame) -> pd.DataFrame:
    """Subset of the grid with ordinary columns (categories would make groupby return empty combinations)."""
    return g.astype({k: str for k in ("spec", "part", "ticker") if k in g}).astype({k: int for k in ("h", "test_year", "seed") if k in g})


def check_provenance(grid: pd.DataFrame, tune: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """One code and one data identity for the whole grid; data = the full panel; tuning = same code, data =
    the panel cut at 31.12.2007 (its own identity)."""
    code, data = grid["code_id"].astype(str).unique(), grid["data_id"].astype(str).unique()
    if len(code) != 1 or len(data) != 1:
        raise ValueError(f"grid with several code or data identities: {list(code)}, {list(data)}")
    with tempfile.TemporaryDirectory() as tmp:
        cut_id = data_id(pd.read_pickle(tuning_panel(PROCESSED / "panel_gk.pkl", Path(tmp))))
    out = {"grid_code_id": code[0] if len(code) == 1 else list(code), "grid_data_id": data[0] if len(data) == 1 else list(data),
           "full_panel_data_id": data_id(panel), "tuning_code_id": list(tune["code_id"].unique()),
           "tuning_data_id": list(tune["data_id"].unique()), "cut_panel_data_id": cut_id}
    ok = (len(code) == 1 and len(data) == 1 and data[0] == out["full_panel_data_id"]
          and out["tuning_code_id"] == [code[0]] and out["tuning_data_id"] == [cut_id])
    if not ok:
        raise ValueError(f"provenance not common to the grid and the tuning: {out}")
    return out


def expected_keys(panel: pd.DataFrame, h: int, years) -> pd.DataFrame:
    """Test keys implied by the protocol: usable origins (rv22 and y_h known) of the test years, sorted."""
    usable = panel["rv22"].notna() & panel[f"y{h}"].notna() & panel["date"].dt.year.isin(list(years))
    return panel.loc[usable, ["ticker", "date"]].sort_values(["ticker", "date"]).reset_index(drop=True)


def with_target(fc: pd.DataFrame, panel: pd.DataFrame, h: int, years, name: str) -> pd.DataFrame:
    """Exact equality of the keys with the expected keys, complete join with the panel, finite targets; returns
    fc with sigma2 = exp(panel y_h). A model's own y column (if any) may differ by CSV rounding only."""
    keys = fc[["ticker", "date"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    exp = expected_keys(panel, h, years)
    if not keys.equals(exp):
        raise ValueError(f"{name} h={h}: keys differ from the expected test keys ({len(keys)} vs {len(exp)} rows)")
    m = fc.merge(panel[["ticker", "date", f"y{h}"]], on=["ticker", "date"], how="left", validate="one_to_one",
                 indicator=True)
    if not (m["_merge"] == "both").all() or not np.isfinite(m[f"y{h}"]).all():
        raise ValueError(f"{name} h={h}: incomplete join with the panel or non-finite target")
    if "y" in m and not np.isfinite(m["y"]).all():
        raise ValueError(f"{name} h={h}: non-finite target in the forecast file")
    m.attrs["max_abs_dy"] = float(np.abs(m["y"] - m[f"y{h}"]).max()) if "y" in m else 0.0
    if m.attrs["max_abs_dy"] > 1e-12:
        raise ValueError(f"{name} h={h}: targets differ from the panel by {m.attrs['max_abs_dy']}")
    return m.drop(columns="_merge").assign(sigma2=np.exp(m[f"y{h}"]))


def holm_t1_t4(dm: pd.DataFrame) -> pd.DataFrame:
    """Holm per loss family; each family must hold exactly one row for each of T1-T4 with a finite p-value."""
    dm = dm.copy()
    for loss in ("qlike", "mse"):
        m = dm["loss"] == loss
        if sorted(dm.loc[m, "test"]) != TESTS or not np.isfinite(dm.loc[m, "pvalue"].to_numpy(float)).all():
            raise ValueError(f"{loss} family: tests {sorted(dm.loc[m, 'test'])}, expected exactly {TESTS} with finite p")
        hb = holm(dict(zip(dm.loc[m, "test"], dm.loc[m, "pvalue"])))
        dm.loc[m, "p_holm"] = dm.loc[m, "test"].map(hb["p_holm"]).to_numpy()
        dm.loc[m, "reject_5pct_holm"] = dm.loc[m, "test"].map(hb["reject_5pct"]).to_numpy()
    return dm


def base_forecasts(panel: pd.DataFrame, out: Path = FORECASTS, tables: Path = TABLES) -> tuple:
    """Test forecasts 2008-2026 with losses: HAR* base, HAR* + calendar and the LSTM base (mean of 3 seeds), h = 1
    and 5, keyed (model, h). Shared by 07_figures_tables and 08_announcements_crises_errors (req. 4.9).
    Returns (fc, configs, provenance)."""
    tune = pd.read_csv(Path(tables) / "lstm_tuning.csv", comment="#")
    configs = {h: tune[(tune["h"] == h) & tune["retained"]]["config"].item() for h in (1, 5)}
    inv = inventory(out, configs)
    inv = inv[inv["spec"] == "base"]
    assert inv["present"].all() and len(inv) == 2 * 19 * 3
    grid = load_grid(inv)
    prov = check_provenance(grid, tune, panel)
    star = pd.read_csv(Path(tables) / "har_validation_2007.csv", comment="#").query("har_star")
    fc = {}
    for h in (1, 5):
        kind = star.loc[star["h"] == h, "model"].item()
        for name in ("base", "calendar"):
            har = pd.read_csv(Path(out) / f"har_{kind}_{name}_h{h}.csv.gz", comment="#", parse_dates=["date"])
            fc[(f"HAR* {name}", h)] = add_losses(with_target(har, panel, h, range(2008, 2027), f"HAR* {name}"))
        g = plain(grid[(grid["h"] == h) & (grid["part"] == "test")])
        fc[("LSTM", h)] = add_losses(with_target(aggregate_seeds(g), panel, h, range(2008, 2027), "LSTM"))
        print(f"h={h}: HAR* = {kind}, LSTM config {configs[h]}, rows {len(fc[('LSTM', h)]):,}")
    return fc, configs, prov


def main(out: Path = FORECASTS, tables: Path = TABLES) -> None:
    tune = pd.read_csv(Path(tables) / "lstm_tuning.csv", comment="#")
    configs = {h: tune[(tune["h"] == h) & tune["retained"]]["config"].item() for h in (1, 5)}
    inv = inventory(out, configs)
    write_csv(inv.assign(path=inv["path"].map(lambda p: p.name)), Path(tables) / "lstm_task_inventory.csv", note="expected grid tasks")
    print(f"grid tasks: {int(inv['present'].sum())}/{len(inv)} present")
    if not inv["present"].all():
        raise ValueError("missing tasks: evaluation stops")
    panel = pd.read_pickle(PROCESSED / "panel_gk.pkl")
    grid = load_grid(inv)
    prov = check_provenance(grid, tune, panel)
    print("provenance:", prov)
    star = pd.read_csv(Path(tables) / "har_validation_2007.csv", comment="#").query("har_star")
    fc, align, losses = {}, [], []
    for h in (1, 5):
        kind = star.loc[star["h"] == h, "model"].item()
        for name in ("base", "calendar"):
            har = pd.read_csv(Path(out) / f"har_{kind}_{name}_h{h}.csv.gz", comment="#", parse_dates=["date"])
            fc[(f"HAR* {name}", h)] = add_losses(with_target(har, panel, h, range(2008, 2027), f"HAR* {name}"))
        for spec in SPECS:
            g = plain(grid[(grid["spec"] == spec) & (grid["h"] == h) & (grid["part"] == "test")])
            m = with_target(aggregate_seeds(g), panel, h, years_of(spec), spec)
            align.append({"spec": spec, "h": h, "rows": len(m), "dates": m["date"].nunique(), "first": m["date"].min().date(),
                          "last": m["date"].max().date(), "keys_equal_expected": True, "max_abs_dy": m.attrs["max_abs_dy"]})
            fc[(spec, h)] = add_losses(m)
    for (name, h), f in fc.items():
        losses.append({"model": name, "h": h, "rows": len(f), "first": f["date"].min().date(), "last": f["date"].max().date(),
                       "qlike": f.groupby("date")["qlike"].mean().mean(), "mse": f.groupby("date")["mse"].mean().mean()})
    pairs = {"T1": (("base", 1), ("HAR* base", 1)), "T2": (("base", 5), ("HAR* base", 5)),
             "T3": (("HAR* calendar", 1), ("HAR* base", 1)), "T4": (("HAR* calendar", 5), ("HAR* base", 5))}
    rows, b6, expl = [], [], []
    for loss in ("qlike", "mse"):
        for test, (a, b) in pairs.items():
            h = a[1]
            rows.append({"test": test, "A": f"LSTM ({configs[h]}, mean of 3 seeds)" if a[0] == "base" else "HAR* + calendar",
                         "B": "HAR*", **dm_pair(fc[a], fc[b], h, loss)})
            b6.append({"test": f"{test} without floored days", **dm_pair(fc[a], fc[b], h, loss, ~floored_target(panel, h))})
        for h in (1, 5):
            expl.append({"pair": "LSTM + calendar vs LSTM", "period": "2008-2026", **dm_pair(fc[("calendar", h)], fc[("base", h)], h, loss)})
            expl.append({"pair": "LSTM + calendar + sep_rev vs LSTM + calendar (from 2008-02-20)", "period": "2016-2026",
                         **dm_pair(fc[("calendar_sep", h)], fc[("calendar08", h)], h, loss)})
    dm = holm_t1_t4(pd.DataFrame(rows))
    dm["family"] = dm["loss"].map({"qlike": "main (QLIKE)", "mse": "secondary (MSE)"})
    write_csv(dm.sort_values(["loss", "test"]), Path(tables) / "dm_main_t1_t4.csv", note="T1-T4 from the forecasts, Holm per loss family")
    write_csv(pd.DataFrame(b6).assign(holm="outside Holm (robustness B6)"), Path(tables) / "dm_t1_t4_without_floored.csv", note="B6")
    write_csv(pd.DataFrame(expl).assign(holm="outside Holm (exploratory)"), Path(tables) / "dm_lstm_fed.csv", note="exploratory, list B5")
    write_csv(pd.DataFrame(losses), Path(tables) / "lstm_losses.csv", note="test losses, mean over stocks then dates")
    write_csv(pd.DataFrame(align), Path(tables) / "lstm_alignment.csv", note="keys equal to the expected test keys")
    fr = grid.groupby(["spec", "h", "test_year"], observed=True)["frozen_channels"].first().reset_index()
    write_csv(fr, Path(tables) / "lstm_frozen_channels.csv", note="Q17a")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for t in ("lstm_alignment", "lstm_losses", "dm_main_t1_t4", "dm_t1_t4_without_floored", "dm_lstm_fed"):
            print(f"\n== {t}\n", pd.read_csv(Path(tables) / f"{t}.csv", comment="#").to_string(index=False))


if __name__ == "__main__":
    main()

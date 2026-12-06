"""Robustness checks R1-R5: Parkinson (R1), 5-year rolling window (R2), 100 stocks drawn from the 367 (R3),
LSTM window of 10 and 44 days (R4), re-training on the whole purged sample (R5); data, splits, HAR, evaluation.

Origin: written by Claude Code (Anthropic) on 2026-12-05 at Dylan Zermatten's request ("Tu peux faire les
robustesse"); decisions Q26a-Q32a, dated note docs/plan-change-2026-12-05-robustness.md (P-024, P-027 to P-030).
The LSTM tasks are in src/robust_lstm.py. Column 'gk' holds the variance of the variant (Parkinson for R1).
"""
import numpy as np
import pandas as pd

from .config import DRAW_SEED, ROOT, VAR_FLOOR
from .har import BASE, calendar, walk_forward
from .splits import window_split
from .volatility import apply_floor, gk_variance, har_features, targets

ROBUST = ROOT / "outputs" / "robustness"
VARIANTS = {"parkinson": "R1", "rolling": "R2", "stocks": "R3", "window10": "R4", "window44": "R4", "full": "R5"}
ROLLING_YEARS = 5                                   # analysis plan, item 8
COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "gk_raw", "gk", "floored", "zero_volume",
        "y1", "y5", "rv1", "rv5", "rv22", "fomc_next_1", "fomc_next_5", "sep_next_1", "sep_next_5"]


def parkinson_variance(df: pd.DataFrame) -> pd.Series:
    """(ln H/L)^2 / (4 ln 2), one value per row (daily variance), high and low only."""
    return np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))


def drawn_tickers(quality: pd.DataFrame, n: int = 100, seed: int = DRAW_SEED) -> list:
    """Q28a: n stocks drawn without replacement among those with full coverage (sorted list), fixed seed."""
    full = sorted(quality.loc[quality["coverage"] >= 0.99, "ticker"])
    return sorted(np.random.default_rng(seed).choice(full, n, replace=False).tolist())


def window_of(variant: str) -> int:
    return {"window10": 10, "window44": 44}.get(variant, 22)


def build_panel(raw: pd.DataFrame, tickers: list, estimator: str = "gk") -> pd.DataFrame:
    """Same chain as 02_clean_merge: variance of the estimator, floor 1e-8, targets, HAR features, FOMC and
    SEP indicators. adj_close is dropped."""
    from .fed_features import fomc_next_h, sep_next_h
    p = (raw[raw["ticker"].isin(tickers)].drop(columns="adj_close").sort_values(["ticker", "date"]).reset_index(drop=True))
    assert not p.duplicated(["ticker", "date"]).any() and p[["open", "high", "low", "close", "volume"]].notna().all().all()
    p["gk_raw"] = (gk_variance if estimator == "gk" else parkinson_variance)(p)
    p["gk"], p["floored"] = apply_floor(p["gk_raw"], VAR_FLOOR)
    p["zero_volume"] = p["volume"] == 0
    p = p.join(targets(p)).join(har_features(p))
    dates = pd.DatetimeIndex(np.sort(p["date"].unique()))
    ind = pd.concat([fomc_next_h(dates, 1), fomc_next_h(dates, 5), sep_next_h(dates, 1), sep_next_h(dates, 5)], axis=1)
    ind.index.name = "date"
    n0 = len(p)
    p = p.merge(ind.reset_index(), on="date", how="left", validate="many_to_one")
    assert len(p) == n0 and p["ticker"].is_monotonic_increasing and p[ind.columns].notna().all().all()
    assert p["gk"].min() >= VAR_FLOOR
    return p[COLS]


def variant_split(panel: pd.DataFrame, h: int, year: int, variant: str) -> dict:
    """window_split, then: R2 keeps the weight origins at most 5 years before the first validation date (Q31a);
    R5 trains on the whole purged sample (Q29a): every usable origin whose target ends by 31 December, i.e. train +
    validation + the h origins between them that window_split leaves out (Codex review of 5.12, B3); R4 (44 days)
    keeps origins with a full window in the same stock."""
    s = window_split(panel, h, year)
    if variant == "rolling":
        s["train"] = s["train"] & (panel["date"] >= s["val_start"] - pd.DateOffset(years=ROLLING_YEARS))
    elif variant == "full":
        s["train"] = s["purged"].copy()
    w = window_of(variant)
    if w > 22:
        ok = panel.groupby("ticker").cumcount() >= w - 1
        s["train"], s["val"] = s["train"] & ok, s["val"] & ok
        assert s["test"][~ok].sum() == 0
    return s


def har_variant(panel: pd.DataFrame, variant: str, h: int, name: str) -> tuple:
    """HAR* (per stock) of a variant, base or + calendar, walk-forward 2008-2026 (Q26a)."""
    feats = BASE if name == "base" else BASE + calendar(h)
    return walk_forward(panel, h, "per_stock", feats, split=lambda p, hh, y: variant_split(p, hh, y, variant))


TESTS5 = {"T1": ("LSTM", "HAR* base", 1), "T2": ("LSTM", "HAR* base", 5),
          "T3": ("HAR* calendar", "HAR* base", 1), "T4": ("HAR* calendar", "HAR* base", 5)}
MAIN_NAMES = {"LSTM": "base", "HAR* base": "HAR* base", "HAR* calendar": "HAR* calendar"}   # names in lstm_losses.csv


def table5_rows(variant: str, fc: dict) -> list:
    """Q32a: one row per variant and test (T1-T4; T1/T2 only for R4), DM in QLIKE and in MSE side by side, outside
    Holm (wide layout, Codex review of 5.12, m7). fc[(model, h)]: forecasts with losses."""
    from .evaluation import dm_pair
    rows = []
    for t, (a, b, h) in TESTS5.items():
        if (a, h) not in fc:
            continue
        row = {"variant": variant, "check": VARIANTS.get(variant, "main"), "test": t, "A": a, "B": b, "h": h}
        for loss in ("qlike", "mse"):
            la, lb = (fc[(m, h)].groupby("date")[loss].mean().mean() for m in (a, b))
            dm = dm_pair(fc[(a, h)], fc[(b, h)], h, loss)
            row.update({f"{loss}_A": la, f"{loss}_B": lb, f"{loss}_mean_d": dm["mean_d"], f"{loss}_stat": dm["stat"],
                        f"{loss}_p": dm["pvalue"], f"{loss}_p_holm": np.nan})
        row.update({"lag": dm["lag"], "T": dm["T"], "n_rows": dm["n_rows"], "holm": "outside Holm (robustness)"})
        rows.append(row)
    return rows


def main_table5_rows(dm_main: pd.DataFrame, losses: pd.DataFrame) -> list:
    """Reference rows of Table 5 from tables/dm_main_t1_t4.csv and tables/lstm_losses.csv: same layout, with the
    raw p-value and the Holm-adjusted p-value of the main families (Codex review of 5.12, m7)."""
    rows = []
    for t, (a, b, h) in TESTS5.items():
        row = {"variant": "main", "check": "main", "test": t, "A": a, "B": b, "h": h}
        for loss in ("qlike", "mse"):
            d = dm_main[(dm_main["test"] == t) & (dm_main["loss"] == loss)].squeeze()
            la, lb = (losses.loc[(losses["model"] == MAIN_NAMES[m]) & (losses["h"] == h), loss].item() for m in (a, b))
            assert np.isclose(la - lb, d["mean_d"], rtol=1e-9, atol=0), (t, loss)
            row.update({f"{loss}_A": la, f"{loss}_B": lb, f"{loss}_mean_d": d["mean_d"], f"{loss}_stat": d["stat"],
                        f"{loss}_p": d["pvalue"], f"{loss}_p_holm": d["p_holm"]})
        row.update({"lag": d["lag"], "T": d["T"], "n_rows": d["n_rows"], "holm": "Holm per loss family (main)"})
        rows.append(row)
    return rows


def har_forecasts(panel: pd.DataFrame, variant: str, folder=ROBUST) -> dict:
    """HAR* base and + calendar of a variant, h = 1 and 5; forecasts saved to outputs/robustness/; with losses."""
    from .evaluation import add_losses
    fc = {}
    for h in (1, 5):
        for name in ("base", "calendar"):
            f, _ = har_variant(panel, variant, h, name)
            f[["ticker", "date", "year", "f"]].to_csv(folder / f"har_{variant}_{name}_h{h}.csv.gz", index=False)
            fc[(f"HAR* {name}", h)] = add_losses(f)
    return fc


def lstm_variant(variant: str, panel: pd.DataFrame, cfgs: dict, folder=ROBUST, main_out=None) -> dict:
    """Read exactly the 114 expected files of a variant and check each one against its own task (Codex review of
    5.12, m8): variant, configuration, h, test year, seed, window, protocol, data identity (data = this panel) and,
    for R5, fixed_epochs = best_epoch of the matching main task; one code identity per variant; only the test rows
    are kept (memory). Mean of the 3 seeds; keys equal to the expected test keys; losses.
    Returns {("LSTM", h): forecasts with a column code_id}."""
    from pathlib import Path
    from .config import FORECASTS, LSTM_SEEDS
    from .ensemble import aggregate_seeds
    from .evaluation import add_losses
    from .lstm_eval import with_target
    from .robust_lstm import PROTOCOL, main_best_epoch
    from .run_parallel import data_id
    from .tuning import tag
    out, did, codes = {}, data_id(panel), set()
    for h in (1, 5):
        pieces = []
        for y in range(2008, 2027):
            for s in LSTM_SEEDS:
                path = Path(folder) / f"lstm_{variant}_{tag(cfgs[h])}_h{h}_{y}_seed{s}.csv.gz"
                if not path.exists():
                    raise FileNotFoundError(f"{variant} h={h}: missing task {path.name}")
                d = pd.read_csv(path, parse_dates=["date"])
                want = {"variant": variant, "config": tag(cfgs[h]), "h": h, "test_year": y, "seed": s,
                        "window": window_of(variant), "protocol": PROTOCOL, "data_id": did}
                if variant == "full":
                    want["fixed_epochs"] = main_best_epoch(cfgs[h], h, y, s, main_out or FORECASTS)
                for k, v in want.items():
                    if d[k].nunique() != 1 or str(d[k].iloc[0]) != str(v):
                        raise ValueError(f"{path.name}: {k} = {sorted(set(d[k].astype(str)))[:3]}, expected {v}")
                if d["code_id"].nunique() != 1 or d["c"].nunique() != 1:
                    raise ValueError(f"{path.name}: several code identities or constants c")
                codes.add(d["code_id"].iloc[0])
                pieces.append(d.loc[d["part"] == "test", ["ticker", "date", "y", "yhat", "c", "test_year", "seed"]].assign(h=h))
        if len(codes) != 1:
            raise ValueError(f"{variant}: several code identities {sorted(codes)}")
        g = pd.concat(pieces, ignore_index=True).assign(spec=variant)
        m = with_target(aggregate_seeds(g), panel, h, range(2008, 2027), f"LSTM {variant}")
        out[("LSTM", h)] = add_losses(m).assign(code_id=next(iter(codes)))
    return out

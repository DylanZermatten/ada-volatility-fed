"""Announcement days, crises, Brown-Forsythe criterion of the Gaussian process, error analysis, HAR diagnostics.

Origin: written by Claude Code (Anthropic) on 2026-12-05 at Dylan Zermatten's request (step of 11.12 moved to 5.12;
decisions Q21a-Q25a, dated note docs/plan-change-2026-12-05.md; analysis plan items 4, 5, 10 and list B5).
Units: losses on the variance scale (QLIKE no unit, MSE squared daily variance); residuals and errors in log-variance.
Dating (Q21a): the loss of origin t belongs to a set of days W if its target period t+1..t+h meets W.
"""
import numpy as np
import pandas as pd
from scipy.stats import levene

from .evaluation import dm_pair
from .har import BASE, HAR
from .splits import window_split

CRISES = {"2008-2009": ("2008-09-15", "2009-06-30"), "2020": ("2020-02-20", "2020-06-30"),
          "2022": ("2022-01-03", "2022-12-30")}          # analysis plan, item 4


def announcement_days(cal: pd.DataFrame) -> pd.DatetimeIndex:
    """Decision days of the scheduled meetings that took place (Q22a: the cancelled meeting is not one)."""
    return pd.DatetimeIndex(sorted(cal.loc[(cal["scheduled"] == 1) & (cal["cancelled"] == 0), "date"]))


def announcement_windows(dates: pd.DatetimeIndex, meetings: pd.DatetimeIndex) -> pd.Series:
    """Trading day -> meeting date for the days m-1, m, m+1 (trading days) of each meeting in the sample."""
    dates = pd.DatetimeIndex(dates)
    ms = meetings[(meetings >= dates[0]) & (meetings <= dates[-1])]
    assert ms.isin(dates).all(), "a meeting day is not a trading day"
    out = {}
    for m, i in zip(ms, dates.get_indexer(ms)):
        for j in range(max(i - 1, 0), min(i + 2, len(dates))):
            out[dates[j]] = m                              # windows of meetings never overlap (checked below)
    assert len(out) == sum(min(i + 2, len(dates)) - max(i - 1, 0) for i in dates.get_indexer(ms)), "overlapping windows"
    return pd.Series(out).sort_index()


def target_meets(dates: pd.DatetimeIndex, days, h: int) -> pd.Series:
    """For each origin t: True if one of the trading days t+1..t+h is in `days` (Q21a)."""
    dates = pd.DatetimeIndex(dates)
    inside = np.asarray(dates.isin(pd.DatetimeIndex(days)))
    hit = np.zeros(len(dates), dtype=bool)
    for k in range(1, h + 1):
        hit[:-k] |= inside[k:]
    return pd.Series(hit, index=dates)


def crisis_days(dates: pd.DatetimeIndex, name: str) -> pd.DatetimeIndex:
    a, b = CRISES[name]
    return pd.DatetimeIndex(dates)[(dates >= a) & (dates <= b)]


def date_cells(calendar: pd.DatetimeIndex, origins: pd.DatetimeIndex, meetings: pd.DatetimeIndex, h: int) -> tuple:
    """Origin-date masks of every cell: announcements, other days, each crisis, each crisis x announcements.
    Windows and target periods are read on the full trading calendar (targets may fall after the last origin);
    the masks are then restricted to the test origins."""
    calendar, origins = pd.DatetimeIndex(calendar), pd.DatetimeIndex(origins)
    assert origins.isin(calendar).all()
    win = announcement_windows(calendar, meetings)
    ann = target_meets(calendar, win.index, h)
    cells = {"announcement [-1,+1]": ann, "other days": ~ann}
    for c in CRISES:
        cr = target_meets(calendar, crisis_days(calendar, c), h)
        cells[f"crisis {c}"] = cr
        cells[f"crisis {c} x announcement"] = cr & ann
    return {k: v.reindex(origins) for k, v in cells.items()}, win, calendar


def meetings_in(mask: pd.Series, win: pd.Series, h: int, calendar: pd.DatetimeIndex) -> int:
    """Number of meetings whose [-1,+1] window is met by the target period of at least one date of the cell."""
    pos = calendar.get_indexer(mask.index[mask.to_numpy()])
    met = set()
    for k in range(1, h + 1):
        p = pos[pos + k < len(calendar)] + k
        met |= set(win.reindex(calendar[p]).dropna())
    return len(met)


# Codex review of 5.12, m4: the Newey-West lags of a cell count retained dates (event time: the last day of one
# window and the first day of the next are neighbours); below MIN_DM_DATES dates the p-value is reported with a warning (decision of 6.12).
MIN_DM_DATES = 30


def cell_table(fc: dict, pairs: dict, cells: dict, win: pd.Series, h: int, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Per cell: dates, meetings, mean losses of each model of each pair (mean over stocks, then dates), mean
    difference A - B and, except for 'other days', the DM test on the cell's dates (list B5, outside Holm)."""
    rows = []
    for cell, mask in cells.items():
        keep_dates = mask.index[mask.to_numpy()]
        for test, (a, b) in pairs.items():
            A, B = fc[a], fc[b]
            sub = A[A["date"].isin(keep_dates)]
            if sub.empty:
                continue
            keep = pd.Series(A["date"].isin(keep_dates).to_numpy(), index=pd.MultiIndex.from_frame(A[["ticker", "date"]]))
            for loss in ("qlike", "mse"):
                la = sub.groupby("date")[loss].mean().mean()
                lb = B[B["date"].isin(keep_dates)].groupby("date")[loss].mean().mean()
                row = {"cell": cell, "test": test, "A": a, "B": b, "h": h, "loss": loss, "dates": sub["date"].nunique(),
                       "meetings": meetings_in(mask, win, h, calendar), "loss_A": la, "loss_B": lb, "mean_diff": la - lb}
                if cell != "other days":
                    dm = dm_pair(A, B, h, loss, keep)
                    row.update({"dm_stat": dm["stat"], "dm_p": dm["pvalue"], "dm_lag": dm["lag"]})
                    if row["dates"] < MIN_DM_DATES:
                        row["dm_note"] = f"fewer than {MIN_DM_DATES} dates: p-value unreliable (asymptotic test on few dates)"
                rows.append(row)
    return pd.DataFrame(rows)


def brown_forsythe(panel: pd.DataFrame, meetings: pd.DatetimeIndex) -> dict:
    """Q23a: per-stock HAR at h = 1 on origins whose target ends by 31.12.2007 (in-sample residuals), daily mean of
    the residuals over stocks dated by the target day; Levene centred on the median, days [-1,+1] vs the others."""
    target_end = panel.groupby("ticker")["date"].shift(-1)
    est = panel["rv22"].notna() & panel["y1"].notna() & (target_end <= pd.Timestamp("2007-12-31"))
    d = panel[est]
    m = HAR("per_stock", BASE).fit(d, "y1")
    resid = d["y1"].to_numpy() - m.predict_log(d)
    daily = pd.Series(resid).groupby(target_end[est].to_numpy()).mean()
    daily.index = pd.DatetimeIndex(daily.index)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    win = announcement_windows(dates[dates <= "2007-12-31"], meetings)
    on = daily.index.isin(win.index)
    stat, p = levene(daily[on], daily[~on], center="median")
    ms = meetings[(meetings >= daily.index.min()) & (meetings <= daily.index.max())]
    return {"stat": float(stat), "pvalue": float(p), "n_window_days": int(on.sum()), "n_other_days": int((~on).sum()),
            "meetings": int(len(ms)), "first_target": daily.index.min().date(), "last_target": daily.index.max().date(),
            "sd_window": float(daily[on].std()), "sd_other": float(daily[~on].std()), "n_rows": int(est.sum()),
            "gp_triggered": bool(p < 0.05)}


def har_star_years(panel: pd.DataFrame, h: int, years=range(2008, 2027)) -> tuple:
    """Per-stock HAR (HAR*) re-estimated each year as in 04_har: test rows with y-hat (log), c, f, residual y - y-hat;
    and the coefficients per year and stock (Q25a)."""
    preds, coefs = [], []
    for y in years:
        s = window_split(panel, h, y)
        m = HAR("per_stock", BASE).fit(panel[s["train"]], f"y{h}")
        te = panel[s["test"]]
        yhat = m.predict_log(te)
        preds.append(pd.DataFrame({"ticker": te["ticker"].to_numpy(), "date": te["date"].to_numpy(), "year": y,
                                   "y": te[f"y{h}"].to_numpy(), "yhat": yhat, "c": m.c, "f": m.c * np.exp(yhat)}))
        coefs.append(m.coefs.reset_index().assign(year=y))
    p = pd.concat(preds, ignore_index=True)
    return p.assign(resid=p["y"] - p["yhat"]), pd.concat(coefs, ignore_index=True)


def mean_acf(resid: pd.DataFrame, lags: int = 22) -> pd.Series:
    """ACF of each stock's test residual series (in date order), averaged over stocks."""
    acfs = []
    for _, g in resid.sort_values("date").groupby("ticker"):
        e = g["resid"].to_numpy() - g["resid"].mean()
        acfs.append([1.0] + [float(e[k:] @ e[:-k] / (e @ e)) for k in range(1, lags + 1)])
    return pd.Series(np.mean(acfs, axis=0), index=range(lags + 1), name="mean_acf")


def error_groups(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean QLIKE, MSE and signed log error ln f - y per group, for the LSTM and HAR* (rows of both models)."""
    g = rows.groupby([by, "model"])
    out = g.agg(rows=("qlike", "size"), dates=("date", "nunique"), qlike=("qlike", "mean"), mse=("mse", "mean"),
                signed_log_error=("err", "mean")).reset_index()
    return out


def error_rows(models: dict, panel: pd.DataFrame, universe: pd.DataFrame, h: int) -> pd.DataFrame:
    """Q24a: rows of the models (name -> forecasts with qlike, mse, f) with the signed log error ln f - y, the year,
    the quintile of rv22 at the origin (pooled over the test rows), the GICS sector and the surprise y - rv22."""
    keys = ["ticker", "date"]
    info = panel[keys + ["rv22", f"y{h}"]].merge(universe[["ticker", "sector"]], on="ticker", how="left", validate="many_to_one")
    out = []
    for name, fc in models.items():
        m = fc[keys + ["f", "qlike", "mse"]].merge(info, on=keys, how="left", validate="one_to_one")
        out.append(m.assign(model=name, err=np.log(m["f"]) - m[f"y{h}"], surprise=m[f"y{h}"] - m["rv22"]))
    r = pd.concat(out, ignore_index=True)
    assert r[["rv22", "sector", f"y{h}"]].notna().all().all(), "missing rv22, sector or target"
    first = r[r["model"] == next(iter(models))]
    edges_rv = first["rv22"].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    edges_s = first["surprise"].quantile([0.1, 0.9]).to_numpy()
    r["rv22_quintile"] = 1 + np.searchsorted(edges_rv, r["rv22"].to_numpy(), side="right")
    r["surprise_group"] = np.select([r["surprise"] >= edges_s[1], r["surprise"] <= edges_s[0]],
                                    ["peaks (top decile)", "calm returns (bottom decile)"], "middle")
    return r.assign(year=r["date"].dt.year)            # year of the origin (18 origins at h = 1 forecast the next year)


def worst_dates(rows: pd.DataFrame, panel: pd.DataFrame, h: int, ref: str, other: str, n: int = 10) -> pd.DataFrame:
    """Q24a: the n forecast origins with the highest daily mean QLIKE of `ref`, with `other` alongside, the MSE of
    both (item 1), the target period t+1..t+h (Q21a: a loss belongs to the period it forecasts; Codex review of
    5.12, m1) and the number of stocks whose target period contains a floored day."""
    from .evaluation import floored_target
    daily = rows.groupby(["date", "model"])[["qlike", "mse"]].mean().unstack()
    top = daily.sort_values(("qlike", ref), ascending=False).head(n)
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    pos = days.get_indexer(top.index)
    assert (pos >= 0).all() and (pos + h < len(days)).all()
    fl = floored_target(panel, h)
    fl = fl[fl].reset_index().groupby("date").size()
    return pd.DataFrame({"origin": top.index.date, "target_start": days[pos + 1].date, "target_end": days[pos + h].date,
                         f"qlike_{ref}": top[("qlike", ref)].to_numpy(), f"qlike_{other}": top[("qlike", other)].to_numpy(),
                         f"mse_{ref}": top[("mse", ref)].to_numpy(), f"mse_{other}": top[("mse", other)].to_numpy(),
                         "stocks_with_floored_target": fl.reindex(top.index).fillna(0).astype(int).to_numpy()})


def binned_residuals(pred: pd.DataFrame, bins: int = 20) -> pd.DataFrame:
    """Q25a: mean log residual by quantile bin of the fitted log variance."""
    b = pd.qcut(pred["yhat"], bins, labels=False)
    return pred.groupby(b).agg(rows=("resid", "size"), fitted_mean=("yhat", "mean"), resid_mean=("resid", "mean"),
                               resid_sd=("resid", "std")).reset_index(names="bin")


def coef_bands(coefs: pd.DataFrame) -> pd.DataFrame:
    """Q25a: per year and coefficient, median and 10-90 % band over the stocks."""
    long = coefs.melt(id_vars=["ticker", "year"], value_vars=["const"] + BASE, var_name="coef")
    g = long.groupby(["year", "coef"])["value"]
    return pd.DataFrame({"median": g.median(), "q10": g.quantile(0.1), "q90": g.quantile(0.9)}).reset_index()

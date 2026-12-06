"""Data of Fig. 1-4 of the paper (references/plan.md, section Papier): each function returns the table that the
figure plots, so every number of a figure is also saved in tables/ (req. 4.11).

Origin: written by Claude Code (Anthropic) on 2026-12-06 at Dylan Zermatten's request ("create 07_figures_tables
with Fig. 1 to 4 of the paper", P-042, R-4.11). Units: volatility in annualised percent (sqrt(252 v) x 100);
losses on the variance scale (QLIKE, no unit).
"""
import numpy as np
import pandas as pd

from .losses import daily_mean
from .splits import window_split

# models compared in Fig. 3 and 4, in a fixed order (fixed colour per model across figures)
MODELS = ("HAR* base", "HAR* calendar", "LSTM")
DIFFS = {"LSTM - HAR*": ("LSTM", "HAR* base"), "HAR* + calendar - HAR*": ("HAR* calendar", "HAR* base")}


def walkforward_windows(panel: pd.DataFrame, h: int = 1, years=range(2008, 2027)) -> pd.DataFrame:
    """Fig. 1: for each test year, first and last dates of the weight-fitting, validation and test origins,
    read from the actual masks of splits.window_split (not from the rule written by hand)."""
    rows = []
    for y in years:
        s = window_split(panel, h, y)
        for part in ("train", "val", "test"):
            d = panel.loc[s[part], "date"]
            rows.append({"h": h, "test_year": y, "part": part, "first": d.min(), "last": d.max(),
                         "origins": int(s[part].sum())})
    out = pd.DataFrame(rows)
    w = out.pivot(index="test_year", columns="part", values=["first", "last"])
    assert (w[("last", "train")] < w[("first", "val")]).all() and (w[("last", "val")] < w[("first", "test")]).all()
    assert (w[("first", "train")] == w[("first", "train")].iloc[0]).all(), "expanding window: same first origin"
    return out


def mean_volatility(panel: pd.DataFrame, smooth: int = 22) -> pd.DataFrame:
    """Fig. 2: cross-sectional mean of the annualised Garman-Klass volatility (floored variance) per date, and its
    trailing mean over `smooth` trading days."""
    vol = np.sqrt(252 * panel["gk"]) * 100
    m = vol.groupby(panel["date"]).mean().rename("mean_vol_pct").to_frame()
    n = panel.groupby("date")["ticker"].nunique()
    assert (n == n.max()).all(), "every date must hold every stock"
    m[f"mean_vol_pct_{smooth}d"] = m["mean_vol_pct"].rolling(smooth).mean()
    return m.reset_index()


def daily_loss_differences(fc: dict, loss: str = "qlike") -> pd.DataFrame:
    """Fig. 3: daily cross-sectional mean loss of A minus that of B (the d_t of the DM tests) and its cumulative
    sum, for LSTM vs HAR* and HAR* + calendar vs HAR*, h = 1 and 5. Negative = A has the lower loss."""
    rows = []
    for h in (1, 5):
        for name, (a, b) in DIFFS.items():
            key = ["ticker", "date"]
            m = fc[(a, h)][key + [loss]].merge(fc[(b, h)][key + [loss]], on=key, suffixes=("_a", "_b"),
                                               validate="one_to_one")
            assert len(m) == len(fc[(a, h)]) == len(fc[(b, h)])
            d = (daily_mean(m, f"{loss}_a") - daily_mean(m, f"{loss}_b")).rename("d")
            rows.append(d.reset_index().assign(h=h, pair=name, cum_d=d.cumsum().to_numpy()))
    return pd.concat(rows, ignore_index=True)[["h", "pair", "date", "d", "cum_d"]]


def event_losses(fc: dict, calendar: pd.DatetimeIndex, meetings: pd.DatetimeIndex, k_max: int = 5,
                 loss: str = "qlike") -> pd.DataFrame:
    """Fig. 4: mean loss by event day k = position of the first target day t+1 minus that of the meeting, in
    trading days, k = -k_max..k_max. Per model and h: daily cross-sectional mean, then mean over the meetings
    whose whole event window holds test origins (same meetings for every model and k)."""
    calendar = pd.DatetimeIndex(calendar)
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    rows = []
    for h in (1, 5):
        daily = {mod: daily_mean(fc[(mod, h)], loss) for mod in MODELS}
        origins = daily[MODELS[0]].index
        assert all(daily[mod].index.equals(origins) for mod in MODELS)
        for m in meetings[(meetings >= calendar[0]) & (meetings <= calendar[-1])]:
            # origin t with first target day t+1 = meeting + k, i.e. t = calendar[pos(m) + k - 1]
            idx = [pos[m] + k - 1 for k in range(-k_max, k_max + 1)]
            if min(idx) < 0 or max(idx) >= len(calendar):
                continue
            ts = calendar[idx]
            if not ts.isin(origins).all():
                continue
            for mod in MODELS:
                rows += [{"h": h, "model": mod, "meeting": m, "k": k, "loss": daily[mod][t]}
                         for k, t in zip(range(-k_max, k_max + 1), ts)]
    ev = pd.DataFrame(rows)
    out = ev.groupby(["h", "model", "k"])["loss"].agg(["mean", "count"]).reset_index()
    assert out.groupby("h")["count"].nunique().eq(1).all(), "same meetings for every model and k"
    return out.rename(columns={"mean": f"mean_{loss}", "count": "meetings"})

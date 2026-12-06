"""HAR in log-variance: per-stock OLS and pooled OLS with one intercept per stock; walk-forward.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request ("phase C: HAR").
Rules: docs/analysis_plan.md (items 3, 7 and section of 2026-12-01, B3).
Units: y and rv1, rv5, rv22 are log daily variances; fomc_next_h, sep_next_h are 0/1. Every regressor of
row t is known at the close of t; the target y_h covers t+1..t+h. Forecasts are c * exp(y-hat) > 0.
"""
import numpy as np
import pandas as pd

from .evaluation import nw_lag
from .losses import bias_constant, to_variance
from .splits import window_split

BASE = ["rv1", "rv5", "rv22"]


def calendar(h: int) -> list:
    return [f"fomc_next_{h}", f"sep_next_{h}"]


def driscoll_kraay(Xw: np.ndarray, e: np.ndarray, dates: np.ndarray, L: int) -> np.ndarray:
    """Driscoll-Kraay standard errors: moments summed over stocks per date, Bartlett weights, L lags."""
    u = pd.DataFrame(Xw * e[:, None]).groupby(pd.Series(dates).to_numpy()).sum().sort_index().to_numpy()
    S = u.T @ u
    for k in range(1, L + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (L + 1)) * (G + G.T)
    B = np.linalg.inv(Xw.T @ Xw)
    return np.sqrt(np.diag(B @ S @ B))


class HAR:
    """kind = 'per_stock' (one OLS per stock) or 'pooled' (common slopes, one intercept per stock).

    `common` (per_stock only): regressors with one coefficient shared by all stocks, estimated jointly
    with the per-stock coefficients by Frisch-Waugh (decision Q9a of 2026-12-01).
    """

    def __init__(self, kind: str, features: list, common: list = ()):
        assert kind in ("per_stock", "pooled")
        assert kind == "per_stock" or not common, "in the pooled HAR every slope is common already"
        self.kind, self.features, self.common_names = kind, list(features), list(common)

    def fit(self, df: pd.DataFrame, ycol: str) -> "HAR":
        d = df[["ticker", ycol] + self.features + self.common_names]
        assert d.notna().all().all(), "NaN in the estimation sample"
        X, y = d[self.features].to_numpy(float), d[ycol].to_numpy(float)
        self.common = pd.Series(dtype=float)
        # a regressor without variation (e.g. sep_next_h before the first SEP) cannot be estimated: its
        # coefficient is set to 0 and listed in self.dropped (counted and printed by the caller)
        self.dropped = []
        if self.kind == "pooled":
            g = d.groupby("ticker")
            Xw = X - g[self.features].transform("mean").to_numpy()
            yw = y - g[ycol].transform("mean").to_numpy()
            keep = np.abs(Xw).max(axis=0) > 0
            self.dropped = [f for f, k in zip(self.features, keep) if not k]
            b = np.zeros(len(self.features))
            b[keep] = np.linalg.lstsq(Xw[:, keep], yw, rcond=None)[0]
            e = yw - Xw @ b
            dof = len(y) - keep.sum() - g.ngroups
            cov = (e @ e / dof) * np.linalg.inv(Xw[:, keep].T @ Xw[:, keep])
            self.se = pd.Series(np.nan, index=self.features)
            self.se[keep] = np.sqrt(np.diag(cov))              # conventional OLS standard errors (annex)
            self.dk_lag = nw_lag(df["date"].nunique(), int(ycol[1:]))   # same rule as Newey-West (Q11)
            self.se_dk = pd.Series(np.nan, index=self.features)
            self.se_dk[keep] = driscoll_kraay(Xw[:, keep], e, df["date"].to_numpy(), self.dk_lag)
            self.slopes = pd.Series(b, index=self.features)
            self.intercepts = g[ycol].mean() - g[self.features].mean() @ b
            self.coefs = pd.DataFrame([b] * len(self.intercepts), index=self.intercepts.index, columns=self.features)
            self.coefs.insert(0, "const", self.intercepts)
        else:
            rows, design = {}, {}
            for t, g in d.groupby("ticker"):
                Xt = g[self.features].to_numpy(float)
                keep = Xt.std(axis=0) > 0
                self.dropped += [(t, f) for f, k in zip(self.features, keep) if not k]
                design[t] = (np.column_stack([np.ones(len(g)), Xt[:, keep]]), keep)
            if self.common_names:                          # Frisch-Waugh: partial out each stock's regressors
                num = den = 0.0
                for t, g in d.groupby("ticker"):
                    A = design[t][0]
                    P = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]  # noqa: E731
                    xr, yr = P(g[self.common_names].to_numpy(float)), P(g[ycol].to_numpy(float))
                    num, den = num + xr.T @ yr, den + xr.T @ xr
                self.common = pd.Series(np.linalg.solve(np.atleast_2d(den), np.atleast_1d(num)), index=self.common_names)
            for t, g in d.groupby("ticker"):
                A, keep = design[t]
                yt = g[ycol].to_numpy(float) - g[self.common_names].to_numpy(float) @ self.common.to_numpy()
                sol = np.linalg.lstsq(A, yt, rcond=None)[0]
                b = np.zeros(len(self.features))
                b[keep] = sol[1:]
                rows[t] = [sol[0], *b]
            self.coefs = pd.DataFrame.from_dict(rows, orient="index", columns=["const"] + self.features)
        self.coefs.index.name = "ticker"
        self.c = bias_constant(y - self.predict_log(df))      # training residuals only
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        assert df["ticker"].isin(self.coefs.index).all(), "stock without estimated coefficients"
        assert df[self.features].notna().all().all(), "NaN regressor at forecast time"
        C = self.coefs.loc[df["ticker"]].to_numpy()
        out = C[:, 0] + (C[:, 1:] * df[self.features].to_numpy(float)).sum(axis=1)
        if len(self.common):
            out = out + df[self.common_names].to_numpy(float) @ self.common.to_numpy()
        return out

    def predict_var(self, df: pd.DataFrame) -> np.ndarray:
        return to_variance(self.predict_log(df), self.c)


def walk_forward(panel: pd.DataFrame, h: int, kind: str, features: list, years=range(2008, 2027),
                 common: list = (), split=window_split, sep_rev: pd.DataFrame | None = None, drop_dates=()):
    """Re-estimate each 1 January and forecast the test year. Returns (forecasts, log).

    split: window_split (LSTM weight period) or splits.revision_split (revision comparison, Q10a).
    sep_rev: table date x 'sep_rev_<as_of_year>'; the column of the test year is used for training
    and test rows. drop_dates: closes removed from the estimation sample (June 2020 robustness).
    """
    out, log = [], []
    for year in years:
        s = split(panel, h, year)
        p = panel if sep_rev is None else panel.assign(sep_rev=panel["date"].map(sep_rev[f"sep_rev_{year}"]))
        train = s["train"] & ~p["date"].isin(pd.DatetimeIndex(drop_dates))
        m = HAR(kind, features, common).fit(p[train], f"y{h}")
        te = p[s["test"]]
        f = m.predict_var(te)
        out.append(pd.DataFrame({"ticker": te["ticker"].to_numpy(), "date": te["date"].to_numpy(), "year": year,
                                 "sigma2": np.exp(te[f"y{h}"].to_numpy()), "f": f}))
        row = {"year": year, "n_train": int(train.sum()), "n_test": len(te), "c": m.c, "dropped": len(m.dropped),
               "train_first": p.loc[train, "date"].min(), "train_last": p.loc[train, "date"].max()}   # P-023
        if kind == "pooled":
            row.update({f"b_{k}": v for k, v in m.slopes.items()} | {f"se_dk_{k}": v for k, v in m.se_dk.items()}
                       | {f"se_ols_{k}": v for k, v in m.se.items()} | {"dk_lag": m.dk_lag})
        row.update({f"b_{k}": v for k, v in m.common.items()})
        log.append(row)
    return pd.concat(out, ignore_index=True), pd.DataFrame(log)

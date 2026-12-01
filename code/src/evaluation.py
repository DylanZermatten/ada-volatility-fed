"""Diebold-Mariano test with Newey-West variance, Holm correction, output metadata.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request ("phase C").
Rules: docs/analysis_plan.md, item 2 and section of 2026-12-01 (B5).
"""
import math
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import ROOT


def nw_lag(T: int, h: int) -> int:
    """L = max(h - 1, floor(4 (T/100)^(2/9))), T = number of loss dates."""
    return max(h - 1, math.floor(4 * (T / 100) ** (2 / 9)))


def dm_test(d: pd.Series, h: int, lag: int | None = None) -> dict:
    """Two-sided DM test on d_t = mean_i L(A)_it - mean_i L(B)_it (one value per date).

    Negative mean: A has the lower loss. Newey-West (Bartlett) long-run variance with `lag` lags
    (default nw_lag(T, h)); statistic = mean / sqrt(lrv / T), compared with N(0, 1).
    """
    assert isinstance(d.index, pd.DatetimeIndex) and d.index.is_unique and d.index.is_monotonic_increasing, \
        "d must have one value per date, in date order"
    x = d.to_numpy(dtype=float)
    assert np.isfinite(x).all(), "loss differential contains NaN or inf"
    T = len(x)
    L = nw_lag(T, h) if lag is None else lag
    e = x - x.mean()
    lrv = e @ e / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    stat = x.mean() / math.sqrt(lrv / T)
    return {"mean_d": x.mean(), "stat": stat, "pvalue": 2 * norm.sf(abs(stat)), "lag": L, "T": T}


def holm(pvalues: dict, alpha: float = 0.05) -> pd.DataFrame:
    """Holm step-down adjusted p-values for one family of tests."""
    p = pd.Series(pvalues, dtype=float).sort_values()
    m = len(p)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(p)])
    out = pd.DataFrame({"p": p, "p_holm": np.minimum(adj, 1.0)})
    out["reject_5pct"] = out["p_holm"] < alpha
    return out


def metadata(**params) -> dict:
    """Date, working commit (HEAD hash, plus 'uncommitted changes' if git status is not clean), params."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    commit = head + (" + uncommitted changes" if dirty else "")
    return {"created": datetime.now().isoformat(timespec="seconds"), "commit": commit, **params}


def write_csv(df: pd.DataFrame, path, **params) -> None:
    """CSV with '# key: value' metadata lines on top (read back with pd.read_csv(path, comment='#'))."""
    with open(path, "w") as f:
        for k, v in metadata(**params).items():
            f.write(f"# {k}: {v}\n")
        df.to_csv(f, index=False)


def add_losses(fc: pd.DataFrame) -> pd.DataFrame:
    """Add QLIKE and MSE columns (variance scale) to a forecast table with columns sigma2 and f."""
    from .losses import mse, qlike
    return fc.assign(qlike=qlike(fc["sigma2"], fc["f"]), mse=mse(fc["sigma2"], fc["f"]))


def dm_pair(a: pd.DataFrame, b: pd.DataFrame, h: int, loss: str, keep: pd.Series | None = None) -> dict:
    """DM on d_t = daily mean loss of A minus that of B, on the same (ticker, date) rows."""
    from .losses import daily_mean
    key = ["ticker", "date"]
    m = a[key + [loss]].merge(b[key + [loss]], on=key, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(a) == len(b), "A and B must forecast exactly the same rows"
    if keep is not None:                                  # robustness subsets (e.g. without floored days)
        m = m[keep.reindex(pd.MultiIndex.from_frame(m[key])).to_numpy()]
    d = daily_mean(m, f"{loss}_a") - daily_mean(m, f"{loss}_b")
    return {**dm_test(d, h), "loss": loss, "h": h, "n_rows": len(m)}


def floored_target(panel: pd.DataFrame, h: int) -> pd.Series:
    """True where the target window t+1..t+h contains a floored day (variance set to 1e-8)."""
    g = panel.groupby("ticker")["floored"]
    hit = np.zeros(len(panel), dtype=bool)
    for k in range(1, h + 1):
        s = g.shift(-k)                                   # NaN after the last date: no target there, so False
        hit |= s.eq(True).to_numpy()
    return pd.Series(hit, index=pd.MultiIndex.from_frame(panel[["ticker", "date"]]))

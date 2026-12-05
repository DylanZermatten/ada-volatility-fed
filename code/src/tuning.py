"""LSTM tuning on the first window: one variable at a time, validation QLIKE 2007, mean of 3 seeds.

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request
(dated note docs/plan-change-2026-12-02.md, Q12b). Order: units, then learning rate, then dropout;
at most 6 configurations (here 4). Training stays MSE on the log-variance.
"""
import numpy as np
import pandas as pd

from .losses import daily_mean, qlike, to_variance

CONFIG_A = {"hidden": 32, "lr": 1e-3, "dropout": 0.0}          # starting architecture of the plan
STEPS = {1: ("hidden", 16), 2: ("lr", 3e-4), 3: ("dropout", 0.1)}


def tag(cfg: dict) -> str:
    return f"u{cfg['hidden']}-lr{cfg['lr']:g}-d{cfg['dropout']:g}"


def step_configs(step: int, best: dict) -> list:
    """Configurations to train at a step: step 1 compares A with 16 units; later steps add one change."""
    key, value = STEPS[step]
    return ([best] if step == 1 else []) + [{**best, key: value}]


def val_qlike(df: pd.DataFrame, c: float) -> float:
    """Validation QLIKE on the variance scale, as at test time: sigma2-hat = c exp(y-hat), sigma2 = exp(y);
    mean over dates of the cross-sectional mean. df has columns date, y, yhat (log-variances)."""
    y = df["y"].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError(f"{int((~np.isfinite(y)).sum())} validation target(s) NaN or infinite")
    f = to_variance(df["yhat"].to_numpy(), c)
    q = qlike(np.exp(y), f)
    return float(daily_mean(df.assign(q=q), "q").mean())


def config_score(val_by_seed: dict) -> tuple:
    """Q12 with Q16: validation QLIKE of each seed (its own c, mean over stocks of each date, then over
    dates), and the mean of these individual QLIKEs. val_by_seed: {seed: validation rows with y, yhat, c}."""
    per_seed = {s: val_qlike(v, float(v["c"].iloc[0])) for s, v in val_by_seed.items()}
    return per_seed, float(np.mean(list(per_seed.values())))

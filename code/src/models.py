"""Pooled LSTM on 22 daily log-variances: dataset, model, training with early stopping.

Origin: written by Claude Code (Anthropic) on 2026-12-01 at Dylan Zermatten's request
("models.py: LSTM, Dataset of 22-day windows, float32 views"), reviewed by Dylan.
Architecture from references/plan.md (LSTM): 1 layer, linear output, MSE on log-variance.
"""
import copy
import time
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from .config import BATCH_SIZE, LSTM_HIDDEN, LSTM_WINDOW, MAX_EPOCHS, PATIENCE


class LSTMVol(nn.Module):
    """LSTM -> Dropout(p) -> Linear; reads the last hidden state."""

    def __init__(self, hidden: int = LSTM_HIDDEN, dropout: float = 0.0, input_size: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                      # x: (batch, 22, 1 + number of Fed channels)
        h, _ = self.lstm(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class WindowDataset(Dataset):
    """Item = (22 normalised ln v from t-21 to t, normalised y_h at t); `stats` from training only.

    `panel` sorted by (ticker, date), index 0..N-1; `rows` = origin row numbers. A list of
    indices returns a whole batch (BatchSampler), read from a float32 view."""

    def __init__(self, panel: pd.DataFrame, rows: np.ndarray, h: int, stats: pd.DataFrame,
                 extra: list = (), extra_stats: dict | None = None, window: int = LSTM_WINDOW):
        """extra: Fed columns added as channels at each of the 22 steps (value known at its own date).
        extra_stats: from fed_channel_stats (training only): continuous columns (sep_rev) are standardised;
        0/1 indicators are kept as they are (Q13a); a channel constant in the training windows is held at
        that value at every step of every set (Q17a; for a continuous channel the value 0 after centring)."""
        mu = panel["ticker"].map(stats["mean"]).to_numpy()
        sd = panel["ticker"].map(stats["std"]).to_numpy()
        z = ((np.log(panel["gk"].to_numpy()) - mu) / sd).astype(np.float32)
        self.windows = sliding_window_view(z, window)          # view: row j = z[j : j+window]
        self.extra = []
        for col in extra:
            st = (extra_stats or {}).get(col, {"mean": 0.0, "std": 1.0, "const": None})
            v = panel[col].to_numpy(float)
            assert np.isfinite(v).all(), f"NaN in Fed channel {col}"
            if st["const"] is not None:
                v = np.full(len(v), 0.0 if col in CONTINUOUS else st["const"])
            else:
                v = (v - st["mean"]) / st["std"]
            self.extra.append(sliding_window_view(v.astype(np.float32), window))
        self.rows, self.window = np.asarray(rows), window
        self.y_log = panel[f"y{h}"].to_numpy()                 # target in log-variance units
        self.y = ((self.y_log - mu) / sd).astype(np.float32)
        self.mu, self.sd = mu, sd
        tick = panel["ticker"].to_numpy()
        assert (tick[self.rows - window + 1] == tick[self.rows]).all(), "window crosses tickers"
        assert np.isfinite(self.y[self.rows]).all()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[np.asarray(idx)]
        j = r - self.window + 1
        x = np.stack([self.windows[j]] + [w[j] for w in self.extra], axis=-1)
        return torch.from_numpy(x), torch.as_tensor(self.y[r])        # works for one index or a list


CONTINUOUS = ("sep_rev",)


def fed_channel_stats(panel: pd.DataFrame, train: pd.Series, cols: list, window: int = LSTM_WINDOW) -> dict:
    """Per Fed channel, from training only: 'const' = its value if it never varies over the rows seen by the
    training windows (Q17a), else None; 'mean', 'std' over the training origins for continuous channels
    (centring of sep_rev on training, Q18a), 0 and 1 for 0/1 indicators."""
    from .splits import window_rows
    seen, _ = window_rows(panel, train, window)
    out = {}
    for c in cols:
        vals = np.unique(panel.loc[seen, c].to_numpy(float))
        cont = c in CONTINUOUS
        out[c] = {"const": float(vals[0]) if len(vals) == 1 else None,
                  "mean": float(panel.loc[train, c].mean()) if cont else 0.0,
                  "std": float(panel.loc[train, c].std()) if cont else 1.0}
    return out


def loader(ds: Dataset, shuffle: bool, seed: int = 0, batch: int = BATCH_SIZE) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    s = RandomSampler(ds, generator=g) if shuffle else SequentialSampler(ds)
    return DataLoader(ds, sampler=BatchSampler(s, batch, drop_last=False), batch_size=None)


def train_bias_constant(model, train_ds: "WindowDataset") -> float:
    """c = mean exp(training residual), residual in log-variance; same function as HAR (P-004)."""
    from .losses import bias_constant
    return bias_constant(train_ds.y_log[train_ds.rows] - predict(model, train_ds))


@torch.no_grad()
def predict_z(model, ds: WindowDataset) -> np.ndarray:
    """Forecast of the standardised target (ln v - mean) / std of the ticker, training statistics."""
    model.eval()
    return torch.cat([model(x) for x, _ in loader(ds, shuffle=False)]).numpy()


def predict(model, ds: WindowDataset) -> np.ndarray:
    """Forecast of y_h in log-variance units (de-normalised)."""
    return predict_z(model, ds) * ds.sd[ds.rows] + ds.mu[ds.rows]


def fit(model, train_ds, val_ds, lr=1e-3, seed=0, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """Adam on train_mse_z; early stopping, restoration and best_epoch on val_mse_z, the same MSE on the
    standardised log targets (Q19a). val_mse_log (log-variance units) is recorded for information only."""
    opt, mse = torch.optim.Adam(model.parameters(), lr=lr), nn.MSELoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    yv = val_ds.y[val_ds.rows].astype(float)
    for epoch in range(1, max_epochs + 1):
        t0, tot = time.perf_counter(), 0.0
        model.train()
        for x, y in loader(train_ds, shuffle=True, seed=seed + epoch):
            opt.zero_grad()
            loss = mse(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        zv = predict_z(model, val_ds).astype(float)
        val_z = float(np.mean((zv - yv) ** 2))
        val_log = float(np.mean((zv * val_ds.sd[val_ds.rows] + val_ds.mu[val_ds.rows]
                                 - val_ds.y_log[val_ds.rows]) ** 2))
        hist.append({"epoch": epoch, "train_mse_z": tot / len(train_ds), "val_mse_z": val_z,
                     "val_mse_log": val_log, "seconds": time.perf_counter() - t0})
        if val_z < best:
            best, best_state, wait = val_z, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist = pd.DataFrame(hist)
    hist.attrs["best_epoch"] = int(hist.loc[hist["val_mse_z"].idxmin(), "epoch"])
    return hist

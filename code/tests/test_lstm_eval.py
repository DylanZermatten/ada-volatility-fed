"""Evaluation checks after the review of 2.12.2026, 23:03 (points 1, 2 and 4).

Origin: written by Claude Code (Anthropic) on 2026-12-02 at Dylan Zermatten's request. Each test fails on the
evaluation code as it was before the correction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import lstm_eval as le  # noqa: E402


def _dm(drop=None, dup=None, nan=None):
    rows = [{"test": t, "loss": l, "pvalue": p} for l in ("qlike", "mse")
            for t, p in zip(le.TESTS, (0.1, 0.02, 0.3, 0.2))]
    d = pd.DataFrame(rows)
    if drop:
        d = d[~((d["test"] == drop) & (d["loss"] == "qlike"))]
    if dup:
        d = pd.concat([d, d[(d["test"] == dup) & (d["loss"] == "mse")].assign(pvalue=0.001)])
    if nan:
        d.loc[(d["test"] == nan) & (d["loss"] == "qlike"), "pvalue"] = np.nan
    return d


def test_holm_needs_exactly_t1_to_t4():
    out = le.holm_t1_t4(_dm())
    assert out["p_holm"].notna().all() and len(out) == 8
    for bad in (dict(drop="T3"), dict(dup="T4"), dict(nan="T1")):
        with pytest.raises(ValueError):
            le.holm_t1_t4(_dm(**bad))


@pytest.fixture()
def panel():
    dates = pd.bdate_range("2007-12-03", "2010-01-29")
    p = pd.concat([pd.DataFrame({"ticker": t, "date": dates}) for t in ("A", "B")], ignore_index=True)
    p["y1"] = -9.0
    p["rv22"] = -9.0
    p.loc[p.groupby("ticker").cumcount() < 21, "rv22"] = np.nan
    return p


def _fc(panel, years):
    k = le.expected_keys(panel, 1, years)
    return k.assign(y=-9.0, f=1e-4)


def test_alignment_accepts_the_expected_keys(panel):
    m = le.with_target(_fc(panel, range(2008, 2011)), panel, 1, range(2008, 2011), "x")
    assert len(m) == len(le.expected_keys(panel, 1, range(2008, 2011))) and m.attrs["max_abs_dy"] == 0


def test_alignment_rejects_a_missing_year(panel):
    fc = _fc(panel, range(2008, 2011))
    with pytest.raises(ValueError):
        le.with_target(fc[fc["date"].dt.year != 2009], panel, 1, range(2008, 2011), "x")


def test_alignment_rejects_a_key_absent_from_the_panel(panel):
    fc = _fc(panel, range(2008, 2011))
    fc.loc[fc.index[5], "date"] = pd.Timestamp("2008-01-05")             # a Saturday, not in the panel
    with pytest.raises(ValueError):
        le.with_target(fc, panel, 1, range(2008, 2011), "x")


def test_alignment_rejects_a_non_finite_target(panel):
    q = panel.copy()
    q.loc[q.index[100], "y1"] = np.inf
    with pytest.raises(ValueError):
        le.with_target(_fc(panel, range(2008, 2011)), q, 1, range(2008, 2011), "x")


def test_load_grid_reads_only_inventory_paths_and_checks_parameters(tmp_path):
    from src.config import MAX_EPOCHS
    from src.run_parallel import PROTOCOL
    good = {"spec": "base", "h": 1, "test_year": 2008, "seed": 42, "config": "u32-lr0.001-d0", "protocol": PROTOCOL,
            "max_epochs": MAX_EPOCHS, "code_id": "a", "data_id": "b", "frozen_channels": "none", "c": 1.1,
            "ticker": "A", "y": -8.0, "yhat": -8.1, "f": 1.1 * np.exp(-8.1)}
    f = tmp_path / "lstm_base_u32-lr0.001-d0_h1_2008_seed42.csv.gz"
    pd.DataFrame([{**good, "part": "val", "date": "2007-12-03"}, {**good, "part": "test", "date": "2008-01-02"}]).to_csv(f, index=False)
    (tmp_path / "lstm_base_u32-lr0.001-d0_h1_2030_seed42.csv.gz").write_text("stray file never read")
    inv = pd.DataFrame([{"spec": "base", "h": 1, "test_year": 2008, "seed": 42, "config": "u32-lr0.001-d0", "path": f}])
    assert len(le.load_grid(inv)) == 1 and set(le.load_grid(inv)["part"]) == {"test"}      # test rows only (B4)
    assert len(le.load_grid(inv, parts=("val", "test"))) == 2
    pd.read_csv(f).assign(seed=43).to_csv(f, index=False)                 # wrong parameter inside the file
    with pytest.raises(ValueError):
        le.load_grid(inv)


def test_provenance_must_be_common_to_the_grid():
    with pytest.raises(ValueError):
        le.check_provenance(pd.DataFrame({"code_id": ["a", "b"], "data_id": ["d", "d"]}),
                            pd.DataFrame({"code_id": ["a"], "data_id": ["x"]}), pd.DataFrame({"x": [1]}))

"""scripts/band_limited_table.py: units shared by every model, sessions as the mean of their files,
paired MAE changes against a reference, small cells left out."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
blt = pytest.importorskip("band_limited_table")


def meta(n=200, sessions=False, seed=0):
    rng = np.random.default_rng(seed)
    stems = [f"r{i}" for i in range(n)]
    m = pd.DataFrame({"subject": [f"s{i // 2}" for i in range(n)], "age": rng.uniform(20, 80, n).round(1),
                      "healthy": [i % 3 == 0 for i in range(n)], "pathological": [i % 3 == 1 for i in range(n)]},
                     index=pd.Index(stems, name="stem"))
    if sessions:              # two files per session, one session per person
        m["session"] = "1"
        m["task"] = ["EC" if i % 2 == 0 else "EO" for i in range(n)]
        m["age"] = m.groupby("subject")["age"].transform("first")
    return m


def test_unit_frame_keeps_units_scored_by_every_model():
    m = meta(10)
    a = pd.Series(m.age + 1.0)
    b = pd.Series(m.age - 2.0).drop(["r3"])
    d = blt.unit_frame(m, {"A": a, "B": b})
    assert len(d) == 9 and "r3" not in set(d.index)
    assert np.allclose(d.A - d.age, 1.0) and np.allclose(d.B - d.age, -2.0)


def test_sessions_are_the_mean_of_their_files():
    m = meta(8, sessions=True)
    p = pd.Series(m.age.to_numpy() + np.where(m.task == "EC", 2.0, 4.0), index=m.index)
    d = blt.unit_frame(m, {"A": p})
    assert len(d) == 4 and np.allclose(d.A - d.age, 3.0)


def test_paired_change_and_interval():
    m = meta(400)
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 4, len(m))
    preds = {"ref": pd.Series(m.age + noise, index=m.index),
             "same": pd.Series(m.age + noise, index=m.index),
             "worse": pd.Series(m.age + noise + np.sign(noise) * 1.0, index=m.index)}   # |error| + 1 everywhere
    rows = {r["model"]: r for r in blt.score(blt.unit_frame(m, preds), list(preds), "ref", n_boot=300)}
    assert rows["same"]["delta"] == pytest.approx(0) and rows["same"]["delta_lo"] == pytest.approx(0)
    assert rows["worse"]["delta"] == pytest.approx(1.0)
    assert rows["worse"]["delta_lo"] == pytest.approx(1.0) and rows["worse"]["delta_hi"] == pytest.approx(1.0)
    assert rows["ref"]["mae_lo"] < rows["ref"]["mae"] < rows["ref"]["mae_hi"]
    assert rows["ref"]["people"] == 200


def test_small_cells_are_left_out():
    m = meta(40)
    d = blt.unit_frame(m, {"A": pd.Series(m.age, index=m.index)})
    assert blt.big_enough("harvard", d) and not blt.big_enough("harvard", d.iloc[:20])
    assert blt.big_enough("lemon", d.iloc[:12]) and not blt.big_enough("lemon", d.iloc[:8])


def test_table_and_figure(tmp_path):
    pytest.importorskip("matplotlib")
    m = meta(300)
    rng = np.random.default_rng(2)
    preds = {k: pd.Series(m.age + rng.normal(0, s, len(m)), index=m.index)
             for k, s in {"E2L": 4, "band": 4.5, "robust": 5}.items()}
    d = blt.unit_frame(m, preds)
    rows = []
    for subset, g in blt.subsets("harvard", d):
        rows += [{"cohort": "harvard", "subset": subset, **r} for r in blt.score(g, list(preds), "E2L", n_boot=200)]
    df = pd.DataFrame(rows)
    md = blt.markdown(df, list(preds), "E2L", {"band": "band 1–45 Hz"})
    lines = md.strip().splitlines()
    assert lines[0].startswith("| cohort and subset | n | E2L | band 1–45 Hz | robust |")
    assert len(lines) == 2 + 3 and "Harvard, normal report" in md and "[" in lines[2]
    path = tmp_path / "fig.png"
    blt.figure(df, list(preds), "E2L", {}, str(path))
    assert path.stat().st_size > 1000

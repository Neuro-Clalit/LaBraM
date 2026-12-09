"""scripts/age_gap_compare.py: recalibration, the slope of the error on age and its bootstrap."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
agc = pytest.importorskip("age_gap_compare")


def frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 90, n)
    noise = rng.normal(0, 3, n)
    return pd.DataFrame({"age": age, "subject": [f"s{i // 2}" for i in range(n)],      # two recordings a person
                         "compressed": 55 + 0.8 * (age - 55) + noise,                  # error slope -0.2
                         "unbiased": age + 0.9 * noise + rng.normal(0, 1.3, n)})   # mostly the same noise


def test_recalibration_inverts_a_linear_compression():
    x = frame()
    a, b = agc.recalibration(pd.DataFrame({"pred": x.compressed, "age": x.age}))
    fixed = a + b * x.compressed
    assert abs(np.polyfit(fixed, x.age, 1)[0] - 1) < 1e-6          # refitting changes nothing
    assert (fixed - x.age).abs().mean() < (x.compressed - x.age).abs().mean()


def test_slope_matches_polyfit_and_the_interval_covers_the_change():
    x = frame()
    c = agc.slope_change(x, "unbiased", "compressed", n_boot=500)
    for model, key in (("unbiased", "slope new"), ("compressed", "slope ref")):
        assert c[key] == pytest.approx(np.polyfit(x.age, x[model] - x.age, 1)[0], abs=1e-9)
    assert c["change"] == pytest.approx(0.2, abs=0.02)
    assert 0.15 < c["lo"] < c["change"] < c["hi"] < 0.25            # shared noise: a tight interval


def test_mapping_recovers_a_remapped_prediction():
    x = frame()
    control = pd.DataFrame({"pred": x.compressed.to_numpy()}, index=[f"r{i}" for i in range(len(x))])
    penalty = control.assign(pred=control.pred + 0.002 * (control.pred - 50) ** 2)      # older at the ends
    coef, row = agc.mapping(control, penalty)
    assert np.allclose(np.polyval(coef, control.pred), penalty.pred, atol=1e-6)
    assert row["RMS difference, mapped"] < 1e-6 < row["RMS difference, as predicted"]
    with pytest.raises(ValueError):
        agc.mapping(control, penalty.iloc[:-1])


def test_bias_table_hides_small_sets():
    x = frame(40).assign(**{m: 0.0 for m in agc.MODELS})
    for m in agc.MODELS:
        x[m] = x["compressed"]
    t = agc.bias_table([("big", x), ("small", x.iloc[:10])])
    assert np.isfinite(t.loc["big", "slope penalty"])
    assert t.loc["small"].isna().all()

"""scripts/feature_bias_compare.py and fm_compare.report_corrections: age-bias corrections of an
ensemble that is not one of the report's three (its curve is fitted on its own fold models)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import feature_bias_compare as fb  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

ENS = "Fens"


def _people(n, seed, family="harvard"):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"age": rng.uniform(18, 90, n), "subject": [f"{family}{seed}:{i // 2}" for i in range(n)],
                      "family": family, "label": rng.choice(["normal", "abnormal", "unlabelled"], n),
                      "reference": 0}, index=[f"{family}{seed}_{i}" for i in range(n)])
    return x


def _linear(age):          # gap in years of the ensemble on the test split
    return 6.0 - 0.12 * age


def _quadratic(age):       # gap of the fold models out of fold
    return 9.0 - 0.3 * age + 0.002 * age ** 2


def _frames():
    test, ext = _people(400, 1), _people(120, 2, "ext")
    oof = pd.concat([_people(300, 3), _people(200, 4, "temple")])
    oof["fold"] = np.arange(len(oof)) % 5
    for x in (test, ext):
        x[ENS] = x["age"] + _linear(x["age"])
    oof[ENS] = oof["age"] + 50.0                       # a column of the ensemble's own name: must not be read
    oof["fold model"] = oof["age"] + _quadratic(oof["age"])
    return test, ext, oof


def test_report_corrections_fit_each_curve_on_its_own_set():
    test, ext, oof = _frames()
    out = fc.report_corrections(test, ext, [ENS], oof, source={ENS: "fold model"})
    assert list(out) == ["none", "lin-all", "quad-norm", "quad-norm-H", "quad-ref"]
    assert out["none"][0] is test and out["none"][1] is ext
    for x in out["lin-all"]:                           # the test split's line, cross-fitted / fitted on test
        np.testing.assert_allclose(x[ENS], x["age"], atol=1e-8)
    for name in ("quad-norm", "quad-norm-H", "quad-ref"):   # the fold models' quadratic, not the "Fens" column
        for x, raw in zip(out[name], (test, ext)):
            np.testing.assert_allclose(x[ENS] - x["age"], _linear(raw["age"]) - _quadratic(raw["age"]), atol=1e-6)


def test_gemein_default_source_is_unchanged():
    test, _, oof = _frames()
    oof[fc.P4] = oof["age"] + _quadratic(oof["age"])
    test[fc.P4ENS] = test["age"] + _quadratic(test["age"])
    got = fc.gemein(test, [fc.P4ENS], oof)             # OOF_SOURCE: P4ens is fitted on the P4 fold models
    np.testing.assert_allclose(got[fc.P4ENS], test["age"], atol=1e-6)


def test_add_fold_models_needs_the_same_validation_recordings():
    _, _, oof = _frames()
    oof[fc.RV] = oof["age"] + 2.0
    files = {k: (oof.loc[oof["fold"] == k, "age"] - 4.0) for k in range(5)}
    got, source = fb.add_fold_models(oof, ENS, files)
    assert source == {ENS: f"{ENS}, fold model", f"{ENS} + REVEens": f"{ENS}, fold model + REVE"}
    np.testing.assert_allclose(got[source[ENS]], oof["age"] - 4.0)
    np.testing.assert_allclose(got[source[f"{ENS} + REVEens"]], oof["age"] - 1.0)
    files[2] = files[2].iloc[1:]
    with pytest.raises(ValueError, match="fold 2"):
        fb.add_fold_models(oof, ENS, files)
    del files[2]
    with pytest.raises(ValueError, match="no out-of-fold predictions for fold 2"):
        fb.add_fold_models(oof, ENS, files)


def test_block_gives_paired_change_and_leaves_small_cells_empty():
    test, _, _ = _frames()
    test["ref"] = test["age"] + 5.0
    test[ENS] = test["age"] + 3.0
    units = [("all", test), ("small", test.iloc[: fc.MIN_N - 1])]
    b = fb.block(units, ["ref", ENS], [(ENS, "ref")])
    assert b.loc["all", "ref"] == pytest.approx(5.0) and b.loc["all", ENS] == pytest.approx(3.0)
    assert b.loc["all", f"Δ {ENS}"] == pytest.approx(-2.0)
    assert b.loc["all", f"bias {ENS}"] == pytest.approx(3.0)
    assert b.loc["small"].drop(labels=[f"Δ {ENS} [95 % CI]"]).isna().all()
    assert b.loc["small", f"Δ {ENS} [95 % CI]"] == ""


def test_curves_report_the_subtracted_gap():
    test, _, oof = _frames()
    oof["reference"] = 1
    c = fb.curves(test, oof, [ENS], {ENS: "fold model"}).set_index(["correction", "fit set"])
    lin = c.loc[("lin-all", "adult test split")]
    assert lin["gap at 25"] == pytest.approx(_linear(25)) and lin["age^2"] == 0.0 and lin["n fit"] == len(test)
    quad = c.loc[("quad-norm-H", "Harvard out-of-fold normal reports")]
    assert quad["gap at 70"] == pytest.approx(_quadratic(70))
    assert quad["n fit"] == int(((oof["label"] == "normal") & (oof["family"] == "harvard")).sum())

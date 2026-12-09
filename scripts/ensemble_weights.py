"""Does a learned weight between the LaBraM (P4) and the REVE ensemble beat their plain mean?

``P4ens + REVEens`` weighs the two cross-validation ensembles half and half. Here the weight is
learned on recordings no fold model was trained on: every recording of the five validation folds,
predicted by the P4 and the REVE model of its fold (``fm_compare.cv_validation``, adults). Three
rules, each applied to the P4 and the REVE model of every fold and then averaged over the folds:

* ``weight``            -- one weight ``w`` for P4 (REVE gets ``1 - w``), the ``w`` on a 0.01 grid
  with the lowest validation MAE; no change of scale or offset;
* ``weight by age``     -- one such ``w`` per band of the predicted age (the mean of the two
  models' predictions, bands of ``fm_compare.BANDS``): the weight may differ for the young and the old;
* ``weight + recalibration`` -- least squares of age on both predictions with an intercept, i.e. the
  weights and a linear recalibration together.

Each is compared with ``P4ens + REVEens`` on the adult test split and the five external cohorts in
the report's units (paired bootstrap over people, ``fm_compare.compare``) and per age band.

    PYTHONPATH=$PWD .venv/bin/python scripts/ensemble_weights.py --out docs/data/fm_encoders/ensemble_weights
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tech_report_fm_tables as tr  # noqa: E402
from feature_pair_compare import load, show, table  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
RULES = ("weight", "weight by age", "weight + recalibration")


def best_weight(p4, reve, age) -> float:
    """The P4 weight on ``GRID`` with the lowest MAE of ``w * p4 + (1 - w) * reve``."""
    mae = [np.abs(w * p4 + (1 - w) * reve - age).mean() for w in GRID]
    return float(GRID[int(np.argmin(mae))])


def band_of(pred) -> np.ndarray:
    """Index of the age band (``fm_compare.BANDS``) a predicted age falls in; below the first band -> 0."""
    edges = [lo for lo, _, _ in fc.BANDS[1:]]
    return np.searchsorted(edges, pred, side="right")


def fit(val: pd.DataFrame) -> dict:
    """The three rules fitted on out-of-fold validation predictions (columns P4, REVE, age)."""
    p4, reve, age = (val[c].to_numpy(float) for c in (fc.P4, fc.RV, "age"))
    band = band_of((p4 + reve) / 2)
    design = np.c_[np.ones(len(age)), p4, reve]
    return {"weight": best_weight(p4, reve, age),
            "weight by age": [best_weight(p4[band == b], reve[band == b], age[band == b]) for b in range(len(fc.BANDS))],
            "weight + recalibration": np.linalg.lstsq(design, age, rcond=None)[0]}


def apply(rule: str, params, p4, reve) -> np.ndarray:
    p4, reve = np.asarray(p4, float), np.asarray(reve, float)
    if rule == "weight":
        return params * p4 + (1 - params) * reve
    if rule == "weight by age":
        w = np.asarray(params)[band_of((p4 + reve) / 2)]
        return w * p4 + (1 - w) * reve
    return params[0] + params[1] * p4 + params[2] * reve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)

    val = fc.cv_validation(min_age=18.0)
    params = fit(val)
    rows = [{"rule": "weight", "term": "P4 weight", "value": params["weight"]}]
    rows += [{"rule": "weight by age", "term": f"P4 weight, predicted age {name}", "value": w}
             for (_, _, name), w in zip(fc.BANDS, params["weight by age"])]
    rows += [{"rule": "weight + recalibration", "term": t, "value": v}
             for t, v in zip(("intercept", "P4 coefficient", "REVE coefficient"), params["weight + recalibration"])]
    fitted = pd.DataFrame(rows)
    fitted.to_csv(os.path.join(args.out, "fitted.csv"), index=False)
    print(f"fitted on {len(val)} out-of-fold validation recordings of {val['subject'].nunique()} people")
    print(fitted.round(3).to_string(index=False))
    # validation MAE of each rule against the plain mean (in sample for the rules: 1 to 6 parameters)
    err = {"mean": np.abs(val[fc.PAIR] - val["age"]).mean()}
    err.update({r: np.abs(apply(r, params[r], val[fc.P4], val[fc.RV]) - val["age"]).mean() for r in RULES})
    print("validation MAE:", {k: round(float(v), 3) for k, v in err.items()})

    test, ext = load({})
    for x in (test, ext):
        for r in RULES:      # each fold's pair of models, then the mean over folds: an ensemble of ten models
            x[r] = np.mean([apply(r, params[r], x[f"P4 f{k}"], x[f"REVE f{k}"]) for k in fc.FOLDS], axis=0)
    names = list(RULES)
    c = table(tr.sets(test, ext), [fc.P4ENS, fc.REVEENS, fc.BOTH] + names, names, fc.BOTH)
    show("Learned weights against the plain mean", c, [fc.P4ENS, fc.REVEENS, fc.BOTH] + names, names)
    c.to_csv(os.path.join(args.out, "sets.csv"))

    bands = []
    for label, x in (("Test split", test), ("External cohorts", ext)):
        b = fc.band_table(x, [fc.BOTH] + names, deltas=names, ref=fc.BOTH)
        print(f"\n== {label} by age band (Δ against {fc.BOTH})")
        print(b.round(2).to_string())
        bands.append(b.assign(units=label))
    pd.concat(bands).to_csv(os.path.join(args.out, "age_bands.csv"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

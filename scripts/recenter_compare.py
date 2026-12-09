"""Does re-centring the handcrafted window features on the scored cohort help? (evaluation only)

``scripts/eval_age_by_cohort.py --recenter`` scores a bag run with ``mil.window_features`` after taking
the tangent-space references of its band covariances (``cov``), also the feature means (``cov+mean``),
from the scored cohort, or the references from each recording (``recording``), instead of from the
training windows. Nothing is retrained and no label is read. This compares each such scoring of one run
with its plain scoring, per test set in the report's units (``scripts/tech_report_fm_tables.py``: adults,
TDBRAIN and Dortmund as sessions):

* ``mae.csv``  -- MAE of the P4 model of the fold, of the plain and of every re-centred scoring, and the
  paired change of each re-centred scoring against the plain one with its 95 % interval over people
  (``fm_compare.compare``);
* ``bias.csv`` -- the mean real age of each set, and per scoring the mean signed error (predicted - real
  age) and the Pearson correlation of predicted and real age: a re-centring that moves a whole cohort
  shows in the first, not in the second.

A variant that was not scored on every cohort (a ``<cohort>.json`` missing from its folder) is compared
on the sets it covers and left empty elsewhere.

    R=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1
    PYTHONPATH=$PWD .venv/bin/python scripts/recenter_compare.py --plain $R/eval \\
        --variant cov=$R/eval_recenter_cov --variant "cov + mean=$R/eval_recenter_cov_mean" \\
        --variant recording=$R/eval_recenter_recording --out docs/data/window_features/recenter_fold0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tech_report_fm_tables as tr  # noqa: E402
from external_cohort_table import load_meta  # noqa: E402
from feature_pair_compare import SESSION_COHORTS, run_predictions, show, table  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

PLAIN = "plain"


def load(runs: dict):
    """(test split, external cohorts in report units) with one column per scoring; a cohort a
    scoring has no file for stays empty (``feature_pair_compare.load`` requires all of them)."""
    test, _ = fc.test_split()
    ext = fc.external()

    def cohort(folder, key):
        if os.path.exists(os.path.join(folder, f"{key}.json")):
            return run_predictions(folder, key)
        return pd.Series(dtype=float)
    for name, folder in runs.items():
        test[name] = cohort(folder, "own").reindex(test.index)
        ext[name] = pd.concat([cohort(folder, c) for c in fc.EXTERNAL]).groupby(level=0).first().reindex(ext.index)
    meta = {c: load_meta(os.path.join(fc.EXT_ROOT, fc.EXTERNAL[c], "cohorts", f"{c}_v1")) for c in SESSION_COHORTS}
    fold_cols = [f"P4 f{k}" for k in fc.FOLDS]
    return test, tr.sessions(ext, fold_cols + list(runs), meta)


def covered(units, model):
    """The sets in which every recording has a prediction of ``model``."""
    return [(name, s) for name, s in units if len(s) and s[model].notna().all()]


def bias_table(units, models) -> pd.DataFrame:
    """Per set: n, people, mean real age, and per model the mean signed error and Pearson r
    (sets below the small-cell limits of ``fm_compare.compare`` are left empty)."""
    rows = []
    for name, s in units:
        row = {"": name, "n": len(s), "People": s["subject"].nunique()}
        if len(s) < fc.MIN_N or row["People"] < fc.MIN_SUBJECTS:
            rows.append({"": name})
            continue
        row["mean age"] = s["age"].mean()
        for m in models:
            row[f"bias {m}"] = (s[m] - s["age"]).mean()
        for m in models:
            row[f"r {m}"] = float(np.corrcoef(s[m], s["age"])[0, 1])
        rows.append(row)
    return pd.DataFrame(rows).set_index("")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", required=True, help="eval folder of the run scored as trained")
    ap.add_argument("--variant", action="append", required=True, metavar="NAME=EVAL_DIR",
                    help="eval folder of the same run scored with --recenter (repeat)")
    ap.add_argument("--fold", type=int, default=0, help="CV fold of the run (its P4 model is listed next to it)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = dict(v.split("=", 1) for v in args.variant)
    if PLAIN in variants:
        ap.error(f"--variant: the name {PLAIN!r} is taken by --plain")
    test, ext = load({PLAIN: args.plain, **variants})
    units = tr.sets(test, ext)
    names = list(variants)
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)

    base = [f"P4 f{args.fold}", PLAIN]
    c = table(covered(units, PLAIN), base, [], PLAIN)
    b = bias_table(covered(units, PLAIN), [PLAIN])
    for name in names:                               # each variant on the sets it was scored on
        part = covered(units, name)
        c = c.join(table(part, [name], [name], PLAIN).drop(columns=["n", "People"]))
        b = b.join(bias_table(part, [name]).drop(columns=["n", "People", "mean age"]))
    c.attrs["ref"] = PLAIN
    b = b[["n", "People", "mean age"] + [f"{k} {m}" for k in ("bias", "r") for m in [PLAIN] + names]]
    models = base + names
    show("Re-centred scoring against the plain scoring of the same model", c, models, names)
    c.to_csv(os.path.join(args.out, "mae.csv"))
    print("\n== Mean signed error (predicted - real age, years) and Pearson r")
    print(b.round(2).to_string())
    b.to_csv(os.path.join(args.out, "bias.csv"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

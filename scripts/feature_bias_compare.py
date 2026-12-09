"""Does a feature ensemble keep its gain after the reports' age-bias corrections?

``scripts/feature_pair_compare.py`` compares a cross-validation ensemble of models with handcrafted
window features (``--ensemble``, one ``--run`` per fold) with the P4 ensemble, and its mean with the
REVE ensemble with P4ens + REVEens, as predicted. This script repeats both comparisons after each
age-bias correction of the technical report (``labram.eval.fm_compare.report_corrections``: none,
lin-all, quad-norm, quad-norm-H, quad-ref), in the report's units (adults; TDBRAIN and Dortmund as
sessions; a correction is applied per recording, before the files of a session are averaged).

The curves of quad-norm, quad-norm-H and quad-ref are fitted on out-of-fold predictions: every
recording of a validation fold scored by the model that held it out. For the feature ensemble these
are its fold models' best-epoch validation files (``--oof RUN=<val_bag_weights_epochNN.parquet>``,
written during training into ``<run folder>/analysis``); for its mean with the REVE ensemble, the mean
of the feature model and the REVE model of the fold. A feature fold model must have scored exactly
the validation recordings of the P4 / REVE model of its fold.

Files in ``--out`` (aggregates only; cells below the small-cell limits of ``fm_compare`` are empty):

* ``corrected.csv`` -- per correction and set (Temple / Harvard by report status, test split, each
  external cohort): MAE of the five ensembles, the paired change of the feature ensemble against
  P4ens and of its mean with REVEens against P4ens + REVEens (95 % interval over people), and each
  ensemble's mean signed error (``bias <model>``: predicted minus real age);
* ``corrected_bands.csv`` -- the same per age group of the test split, of the four pooled external
  cohorts and of each external cohort;
* ``bias_curves.csv`` -- the fitted curve of each correction and ensemble: fit-set size,
  coefficients, and the gap it subtracts at ages 20, 25, 45 and 70.

Usage::

    R=/data/runs/heedb/feature_candidates/runs
    PYTHONPATH=$PWD .venv/bin/python scripts/feature_bias_compare.py \\
        --run F0@0=$R/P4F_LN_L1/eval --oof F0=$R/P4F_LN_L1/analysis/val_bag_weights_epoch15.parquet \\
        ... --run F4@4=$R/P4F_LN_L1_f4/eval --oof F4=$R/P4F_LN_L1_f4/analysis/val_bag_weights_epoch16.parquet \\
        --ensemble "P4F_LN_L1ens=F0,F1,F2,F3,F4" --out docs/data/window_features/P4F_LN_L1_cv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_pair_compare as fpc  # noqa: E402
import tech_report_fm_tables as tr  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

AGES = (20, 25, 45, 70)        # ages (years) at which bias_curves.csv gives the subtracted gap


def add_fold_models(oof: pd.DataFrame, name: str, files: dict):
    """``oof`` (``fm_compare.cv_validation``) with the fold models of the ensemble ``name``:
    ``files[k]`` holds the validation predictions of its model of fold ``k``. Returns the frame and
    the map ensemble -> out-of-fold column for ``name`` and for ``name + REVEens`` (the mean of the
    feature model and the REVE model of the fold)."""
    col, pair = f"{name}, fold model", f"{name}, fold model + REVE"
    pred = pd.Series(np.nan, index=oof.index)
    for k in sorted(oof["fold"].unique()):
        if k not in files:
            raise ValueError(f"{name}: no out-of-fold predictions for fold {k}")
        p = files[k] if isinstance(files[k], pd.Series) else fc.bag_predictions(files[k])
        rows = oof.index[oof["fold"] == k]
        if set(p.index) != set(rows):
            raise ValueError(f"{name}, fold {k}: {len(p)} validation recordings scored, "
                             f"{len(rows)} by the P4 / REVE model of the fold ({len(set(p.index) ^ set(rows))} differ)")
        pred.loc[rows] = p.reindex(rows).to_numpy()
    oof = oof.copy()
    oof[col] = pred
    oof[pair] = (oof[col] + oof[fc.RV]) / 2
    return oof, {name: col, f"{name} + REVEens": pair}


def band_units(test: pd.DataFrame, ext: pd.DataFrame):
    """Age groups of the test split, of the four pooled external cohorts and of each external cohort."""
    bands = tr.band_sets(test, ext[ext.cohort.isin(tr.FOUR)])
    for c in fc.EXTERNAL:
        x = ext[ext.cohort == c]
        bands += [(f"{fc.NAME[c]}|{lab}", x[(x.age >= lo) & (x.age < hi)]) for lo, hi, lab in fc.BANDS]
    return bands


def block(units, models, pairs) -> pd.DataFrame:
    """MAE of ``models``, the paired change of each (new, reference) of ``pairs`` and the mean signed
    error of ``models`` per unit set."""
    out = fc.compare(units, models)
    for new, ref in pairs:
        d = fpc.table(units, [ref, new], [new], ref)
        out = out.join(d[[c for c in d if c.startswith("Δ ")]])
    return out.join(fpc.signed(units, models))


def tables(corrections: dict, models, pairs, meta):
    """(per set, per age group): one block of rows per correction of ``corrections``
    (name -> (test split, external recordings))."""
    by_set, by_band = [], []
    for name, (t, x) in corrections.items():
        e = tr.sessions(x, list(models), meta)
        for rows, units in ((by_set, tr.sets(t, e)), (by_band, band_units(t, e))):
            b = block(units, models, pairs)
            b.insert(0, "correction", name)
            rows.append(b.rename_axis("set").reset_index())
    return pd.concat(by_set, ignore_index=True), pd.concat(by_band, ignore_index=True)


def curves(test: pd.DataFrame, oof: pd.DataFrame, models, source: dict) -> pd.DataFrame:
    """The curve each correction subtracts, per ensemble: fit set and its size, polynomial
    coefficients of the gap on the real age (``fm_compare.bias_curve``) and its value at ``AGES``.
    lin-all on the test split itself is cross-fitted (five lines); the row gives the line of the whole
    adult test split, which corrects the external cohorts."""
    normal = oof[oof["label"] == "normal"]
    ref = oof[fc.reference_fit_set(oof)]
    fits = [("lin-all", "adult test split", test, 1, False),
            ("quad-norm", "out-of-fold normal reports", normal, 2, True),
            ("quad-norm-H", "Harvard out-of-fold normal reports", normal[normal["family"] == "harvard"], 2, True),
            ("quad-ref", "out-of-fold reference set, Harvard", ref[ref["family"] == "harvard"], 2, True),
            ("quad-ref", "out-of-fold reference set, Temple", ref[ref["family"] == "temple"], 2, True),
            ("quad-ref", "out-of-fold reference set, both (external cohorts)", ref, 2, True)]
    rows = []
    for name, label, fit, degree, out_of_fold in fits:
        for m in models:
            q = fc.bias_curve(fit, source[m] if out_of_fold else m, degree)
            row = {"correction": name, "fit set": label, "n fit": len(fit), "model": m,
                   "age^2": q[0] if degree == 2 else 0.0, "age": q[-2], "constant": q[-1]}
            row.update({f"gap at {a}": float(np.polyval(q, a)) for a in AGES})
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="NAME@FOLD=EVAL_DIR", required=True,
                    help="a model of CV fold FOLD (eval folder of eval_p4_features.sh); repeat")
    ap.add_argument("--oof", action="append", default=[], metavar="NAME=PARQUET", required=True,
                    help="the run's validation predictions at its best epoch (val_bag_weights_epochNN.parquet)")
    ap.add_argument("--ensemble", required=True, metavar="NAME=RUN,RUN,...",
                    help="the cross-validation ensemble: one run per fold")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs, fold_of = {}, {}
    for spec in args.run:
        name, folder = spec.split("=", 1)
        name, _, fold = name.partition("@")
        if not fold:
            ap.error(f"--run {spec!r}: name the fold, NAME@FOLD=EVAL_DIR")
        runs[name], fold_of[name] = folder, int(fold)
    val_file = dict(spec.split("=", 1) for spec in args.oof)
    ens, members = args.ensemble.split("=", 1)
    members = members.split(",")
    if sorted(fold_of[m] for m in members) != sorted(fc.FOLDS):
        ap.error(f"--ensemble: one run per fold of {fc.FOLDS} is needed")
    missing = [m for m in members if m not in val_file]
    if missing:
        ap.error(f"--oof missing for {missing}")

    test, ext = fpc.load(runs, sessions=False)
    both = f"{ens} + REVEens"
    for x in (test, ext):
        x[ens] = x[members].mean(axis=1)
        x[both] = (x[ens] + x[fc.REVEENS]) / 2
    oof, source = add_fold_models(fc.cv_validation(), ens, {fold_of[m]: val_file[m] for m in members})
    source = {**fc.OOF_SOURCE, **source}
    models = [fc.P4ENS, ens, fc.REVEENS, fc.BOTH, both]
    pairs = [(ens, fc.P4ENS), (both, fc.BOTH)]

    by_set, by_band = tables(fc.report_corrections(test, ext, models, oof, source), models, pairs, fpc.session_meta())
    fitted = curves(test, oof, models, source)
    os.makedirs(args.out, exist_ok=True)
    by_set.to_csv(os.path.join(args.out, "corrected.csv"), index=False)
    by_band.to_csv(os.path.join(args.out, "corrected_bands.csv"), index=False)
    fitted.to_csv(os.path.join(args.out, "bias_curves.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 400)
    oof_mae = oof.groupby("fold").apply(lambda g: (g[source[ens]] - g["age"]).abs().mean())
    print("== Out-of-fold MAE of the feature fold models (all ages; the logged best validation MAE)")
    print(oof_mae.round(3).to_string())
    show = ["correction", "set", "n"] + models + [f"Δ {m} [95 % CI]" for m, _ in pairs]
    print(f"\n== Per set (Δ {ens} against {fc.P4ENS}; Δ {both} against {fc.BOTH})")
    print(by_set[show].round(2).to_string(index=False))
    print("\n== Per age group")
    print(by_band[show].round(2).to_string(index=False))
    print("\n== Mean signed error per age group (predicted minus real age, years)")
    print(by_band[["correction", "set"] + [f"bias {m}" for m in models]].round(2).to_string(index=False))
    print("\n== Fitted curves")
    print(fitted.round(4).to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

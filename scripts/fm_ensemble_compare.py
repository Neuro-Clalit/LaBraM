#!/usr/bin/env python
"""Cross-validation ensemble of a foreign-encoder run against the P4 ensemble, per cohort.

Section 7.10 of docs/fm_encoder_onboarding.md. The fold models of a run (e.g. ``RV5_L1``, REVE)
are averaged into one ensemble and compared, on the same recordings, with

* ``p4_same``  the P4_L1 ensemble of the same folds (the fair comparison: as many models, trained
               on the same data);
* ``p4_all``   the P4_L1 ensemble of all its folds;
* ``both``     the mean of ``p4_all`` and the run's ensemble (equal weight per encoder), against
               ``p4_all``.

An ensemble predicts the mean of its members' predictions; MAE and the paired difference with its
95 % interval from 2,000 bootstrap resamples over recordings as in ``fm_external_compare.py``
(``labram.eval.cv_compare.bootstrap_delta_mae``). Cohorts: the held-out test split (all, Harvard,
Temple; first 5 minutes, from the runs' test bag-weight files) and LEMON, Dortmund, TDBRAIN, SRM,
CHBP as scored by ``scripts/external_runs/fm_external.sh score`` (adults). ``--by-report`` adds a
row per report status of the test split and of TDBRAIN.

    python scripts/fm_ensemble_compare.py \\
        --run 0 rv5 RV5_L1_f0 <fold 0 run>/analysis/test_bag_weights_epoch10.parquet \\
        --run 1 rv5_f1 RV5_L1_f1 <fold 1 run>/analysis/test_bag_weights_epoch13.parquet ... \\
        --by-report --out <csv>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fm_external_compare import COHORTS, _p4_test_file, _predictions, _report_labels  # noqa: E402
from paired_bag_mae import recording_predictions  # noqa: E402

from labram.eval.cv_compare import bootstrap_delta_mae  # noqa: E402


def _mae(pred, age):
    return float((pred - age).abs().mean())


def _delta(pred, ref, age, prefix):
    b = bootstrap_delta_mae(pred - age, ref - age)
    return {f"{prefix}d": b["dMAE"], f"{prefix}lo": b["lo"], f"{prefix}hi": b["hi"]}


def compare(name, age, p4, run):
    """One row; ``p4`` and ``run`` are frames of fold predictions (columns = fold numbers)."""
    same = [k for k in run.columns if k in p4.columns]
    p4_same, run_ens, p4_all = p4[same].mean(axis=1), run.mean(axis=1), p4.mean(axis=1)
    both = (p4_all + run_ens) / 2
    row = dict(cohort=name, n=len(age), folds=" ".join(map(str, same)), p4_folds=p4.shape[1],
               p4_single=float(np.mean([_mae(p4[k], age) for k in same])),
               run_single=float(np.mean([_mae(run[k], age) for k in same])),
               p4_same=_mae(p4_same, age), run_ens=_mae(run_ens, age))
    row.update(_delta(run_ens, p4_same, age, "same_"))
    row.update(p4_all=_mae(p4_all, age), **_delta(run_ens, p4_all, age, "all_"))
    row.update(both=_mae(both, age), **_delta(both, p4_all, age, "both_"))
    return row


def test_split(runs, args):
    """(name, age, p4 frame, run frame) per group of the held-out test split."""
    preds = {k: recording_predictions(spec["parquet"]) for k, spec in runs.items()}
    first = preds[min(preds)]
    idx, age = first.index, first.age
    run = pd.DataFrame({k: p.pred.reindex(idx) for k, p in preds.items()})
    p4 = {0: _predictions(args.p4_test, "P4_L1_f0")["P4_L1_f0"]}
    for d in sorted(glob.glob(os.path.join(args.p4_cv, "fold_[1-9]", "cv", "fold_*"))):
        path = _p4_test_file(d)
        if path:
            p4[int(d[-1])] = recording_predictions(path).pred
    p4 = pd.DataFrame(p4).reindex(idx)
    if run.isna().any().any() or p4.isna().any().any():
        raise ValueError("the runs and P4 were not scored on the same test recordings")
    temple = idx.to_series().str.match(r"^[a-z]{8}_s\d+_t\d+$").to_numpy()
    groups = [("test", np.ones(len(idx), bool)), ("test_harvard", ~temple), ("test_temple", temple)]
    if args.by_report:
        label = _report_labels(args.train_cohort).reindex(idx).fillna("unlabelled").to_numpy()
        for base, m in list(groups):
            groups += [(f"{base}_{g}", m & (label == g)) for g in ("normal", "abnormal", "unlabelled")
                       if (m & (label == g)).sum() >= args.min_n]
    for name, m in groups:
        yield name, age[m], p4[m], run[m]


def external(runs, args):
    """(name, age, p4 frame, run frame) per external cohort (adults), and per report status."""
    for cohort, folder in COHORTS.items():
        files = {k: os.path.join(args.eval_dir, f"{cohort}_all_{spec['tag']}.json") for k, spec in runs.items()}
        if not all(os.path.exists(f) for f in files.values()):
            print(f"{cohort}: not scored for every fold, skipped")
            continue
        run = pd.DataFrame({k: _predictions(files[k], runs[k]["name"])[runs[k]["name"]] for k in runs})
        folds = _predictions(os.path.join(args.p4_dir, f"{cohort}_all_p34.json"), "P4_L1_f")
        folds.update(_predictions(os.path.join(args.p4_dir, f"{cohort}_all_p4f3.json"), "P4_L1_f"))
        p4 = pd.DataFrame({int(k[-1]): v for k, v in folds.items()})
        p4 = p4[sorted(p4.columns)]
        cdir = os.path.join(args.cohorts_root, folder, "cohorts", f"{cohort}_v1")
        meta = json.load(open(os.path.join(cdir, "age_metadata.json")))["recordings"]
        age = pd.Series({r: float(v["age"]) for r, v in meta.items() if v.get("age") is not None})
        age, run = age.reindex(p4.index), run.reindex(p4.index)
        if run.isna().any().any() or p4.isna().any().any():
            raise ValueError(f"{cohort}: the runs and P4 were not scored on the same recordings")
        keep = (age >= args.min_age).to_numpy()
        yield cohort, age[keep], p4[keep], run[keep]
        if args.by_report:
            label = _report_labels(cdir).reindex(p4.index).fillna("unlabelled").to_numpy()
            present = [g for g in ("normal", "abnormal", "unlabelled") if (keep & (label == g)).any()]
            if len(present) > 1:
                for g in present:
                    m = keep & (label == g)
                    yield f"{cohort}_{g}", age[m], p4[m], run[m]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=4, action="append", required=True, metavar=("FOLD", "TAG", "NAME", "PARQUET"),
                    help="one fold model: its fold, the tag and name of its external scores "
                         "(<cohort>_all_<TAG>.json, key NAME) and its test bag-weight file at its best epoch")
    ap.add_argument("--by-report", action="store_true")
    ap.add_argument("--min-n", type=int, default=30, help="smallest report group of the test split shown")
    ap.add_argument("--eval-dir", default="/data/runs/heedb/fm_encoders/eval")
    ap.add_argument("--p4-dir", default="/data/runs/heedb/external_eval")
    ap.add_argument("--p4-test", default="/data/runs/fm_probe/p4_f0_rescore.json")
    ap.add_argument("--p4-cv", default="/data/runs/heedb/mil_phased_cv/P4_L1")
    ap.add_argument("--cohorts-root", default="/data/datasets/EEG-public")
    ap.add_argument("--train-cohort", default="/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1")
    ap.add_argument("--min-age", type=float, default=18.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = {int(f): dict(tag=t, name=n, parquet=p) for f, t, n, p in args.run}
    rows = [compare(*g) for g in test_split(runs, args)] + [compare(*g) for g in external(runs, args)]
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.round(2).to_string(index=False))
    print("->", args.out)


if __name__ == "__main__":
    main()

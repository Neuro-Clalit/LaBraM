"""Do models with handcrafted window features (``mil.window_features``) still help once REVE is in the average?

Every model is scored on the adult test split and the five external cohorts in the report's units
(``scripts/tech_report_fm_tables.py``: Temple / Harvard by report status, TDBRAIN and Dortmund as
sessions), with paired differences and 95 % intervals from a bootstrap over people
(``labram.eval.fm_compare.compare``). Three questions, one CSV each in ``--out``:

* ``single.csv`` -- each ``--run`` (a model of one CV fold) against the P4 model of that fold;
* ``pair_with_reve.csv`` -- the mean of each run and the REVE model of that fold against the mean of
  the P4 and the REVE model of that fold: does the feature model still add when REVE is averaged in?
* ``ensemble.csv`` -- each ``--ensemble`` (the mean of its members) against the 5-fold P4 ensemble,
  and averaged with the 5-fold REVE ensemble against P4ens + REVEens (ten models on both sides when
  the ensemble has five members). Members that are all fold-0 models make a *proxy* for a 5-fold
  ensemble: same training recordings, so less diverse than five folds. ``ensemble_bands.csv`` holds
  the same two comparisons per age group of the test split, of the four pooled external cohorts
  (``tech_report_fm_tables.band_sets``) and of each external cohort (groups below the small-cell
  limits are left empty). Both files also carry each ensemble's mean signed error
  (``bias <model>``: predicted minus real age).

``error_correlation.csv`` holds the correlation of the signed test errors of the fold models.
A run is a model of fold ``--fold`` unless its name says otherwise: ``--run NAME@K=EVAL_DIR`` is a
model of fold ``K``, compared with the P4 and REVE models of fold ``K``. With runs of several folds
the three per-fold files carry the fold (``single_f1.csv``, ...), and an ``--ensemble`` of one run per
fold is a real cross-validation ensemble::

    --run F0@0=<eval> --run F1@1=<eval> ... --run F4@4=<eval> --ensemble "P4Fens=F0,F1,F2,F3,F4"
``--contrast "A+B:C+D"`` adds any other paired comparison to ``contrasts.csv``: the mean of the
models before the colon against the mean of those after it. A model is a ``--run`` name, ``P4`` /
``REVE`` (the models of fold ``--fold``; ``P4@K`` / ``REVE@K`` for fold ``K``) or ``P4ens`` /
``REVEens``. For a REVE run with features::

    --run RV5F=<eval> --run P4F_LN=<eval> --contrast "RV5F:REVE" --contrast "P4F_LN+RV5F:P4F_LN+REVE"

A run is the ``eval`` folder written by ``scripts/mil_runs/eval_p4_features.sh``: ``own.json``,
``lemon.json``, ``chbp.json``, ``tdbrain.json``, ``dortmund.json``, ``srm.json``, each with one model's
``splits.test.predictions``. The P4 and REVE fold models and ensembles are those of
``fm_compare.test_split`` / ``external``.

Usage::

    R=/data/runs/heedb/feature_candidates/runs
    PYTHONPATH=$PWD .venv/bin/python scripts/feature_pair_compare.py --fold 0 \\
        --run P4F_L1a=/data/runs/heedb/mil_features/P4F_L1/cv/fold_0/eval --run P4F_L1b=$R/P4F_L1/eval \\
        --run P4F_LN=$R/P4F_LN_L1/eval --run P4F_GREEN=$R/P4F_GREEN_L1/eval --run P4F_REC=$R/P4F_REC_L1/eval \\
        --ensemble "proxy5=P4F_L1a,P4F_L1b,P4F_LN,P4F_GREEN,P4F_REC" --out docs/data/window_features
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tech_report_fm_tables as tr  # noqa: E402
from external_cohort_table import load_meta  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

SESSION_COHORTS = ("tdbrain", "dortmund")


def run_predictions(folder: str, cohort: str) -> pd.Series:
    """Recording -> predicted age of the one model scored in ``<folder>/<cohort>.json``."""
    path = os.path.join(folder, f"{cohort}.json")
    res = json.load(open(path))
    if len(res) != 1:
        raise ValueError(f"{path}: expected one model, found {sorted(res)}")
    (_, model), = res.items()
    return pd.Series(model["splits"]["test"]["predictions"], dtype=float)


def session_meta() -> dict:
    """cohort -> per-file table (subject, session, age, healthy) of the cohorts scored per session."""
    return {c: load_meta(os.path.join(fc.EXT_ROOT, fc.EXTERNAL[c], "cohorts", f"{c}_v1")) for c in SESSION_COHORTS}


def load(runs: dict, sessions: bool = True):
    """(test split, external cohorts in report units) with one column per run next to the
    P4 / REVE fold models and ensembles of ``fm_compare``. ``sessions=False`` leaves the external
    cohorts as one row per recording (an age-bias correction is applied per recording, before
    ``tech_report_fm_tables.sessions``)."""
    test, _ = fc.test_split()
    ext = fc.external()
    for name, folder in runs.items():
        test[name] = run_predictions(folder, "own").reindex(test.index)
        ext[name] = (pd.concat([run_predictions(folder, c) for c in fc.EXTERNAL])
                     .groupby(level=0).first().reindex(ext.index))
        for label, frame in (("test split", test), ("external cohorts", ext)):
            missing = int(frame[name].isna().sum())
            if missing:
                raise ValueError(f"{name}: {missing} recordings of the {label} have no prediction in {folder}")
    if sessions:
        fold_cols = [f"{m} f{k}" for m in ("P4", "REVE") for k in fc.FOLDS]
        ext = tr.sessions(ext, fold_cols + list(runs) + fc.MAIN, session_meta())
    return test, ext


def table(units, models, deltas, ref) -> pd.DataFrame:
    """MAE of ``models`` and the paired change of ``deltas`` against ``ref`` per unit set."""
    c = fc.compare(units, models, deltas=deltas, ref=ref)
    for m in deltas:
        c[f"Δ {m} [95 % CI]"] = [fc.fmt_delta(d, lo, hi) if pd.notna(d) else ""
                                 for d, lo, hi in zip(c[f"Δ {m}"], c[f"Δ {m} lo"], c[f"Δ {m} hi"])]
    c.attrs["ref"] = ref
    return c


def signed(units, models) -> pd.DataFrame:
    """Mean signed error (predicted minus real age, years) of ``models`` per unit set, as ``bias <model>``
    columns; sets below the small-cell limits of ``fm_compare`` are left empty."""
    rows = {}
    for name, s in units:
        ok = len(s) >= fc.MIN_N and s["subject"].nunique() >= fc.MIN_SUBJECTS
        rows[name] = {f"bias {m}": (s[m] - s["age"]).mean() if ok else float("nan") for m in models}
    return pd.DataFrame(rows).T


def mean_column(frames, names, alias) -> str:
    """Name of the column holding the mean of the models ``names`` (added to every frame if new)."""
    unknown = [n for n in names if n not in alias]
    if unknown:
        raise ValueError(f"--contrast: unknown model(s) {unknown}; known: {sorted(alias)}")
    cols = [alias[n] for n in names]
    if len(cols) == 1:
        return cols[0]
    name = " + ".join(cols)
    for x in frames:
        if name not in x:
            x[name] = x[cols].mean(axis=1)
    return name


def show(title: str, c: pd.DataFrame, models, deltas) -> None:
    print(f"\n== {title} (Δ against {c.attrs['ref']}; negative = lower MAE)")
    print(c[["n", "People"] + list(models)].round(2).to_string())
    print(c[[f"Δ {m} [95 % CI]" for m in deltas]].to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="NAME[@FOLD]=EVAL_DIR",
                    help="a model of CV fold FOLD (default --fold); repeat")
    ap.add_argument("--ensemble", action="append", default=[], metavar="NAME=RUN,RUN,...",
                    help="the mean of the named runs, compared with the 5-fold ensembles (repeat)")
    ap.add_argument("--contrast", action="append", default=[], metavar="A+B:C+D",
                    help="the mean of the models A, B, ... against the mean of C, D, ... (repeat); a model is a "
                         "--run name, P4 / REVE (the models of fold --fold; P4@K / REVE@K of fold K) or "
                         "P4ens / REVEens")
    ap.add_argument("--fold", type=int, default=0, help="CV fold of the runs that do not name one")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs, fold_of = {}, {}
    for spec in args.run:
        name, folder = spec.split("=", 1)
        name, _, fold = name.partition("@")
        runs[name], fold_of[name] = folder, int(fold) if fold else args.fold
    if not runs:
        ap.error("give at least one --run NAME=EVAL_DIR")
    unknown = sorted({k for k in fold_of.values() if k not in fc.FOLDS})
    if unknown:
        ap.error(f"--run: no P4 / REVE model of fold(s) {unknown}")
    ensembles = {n: m.split(",") for n, m in (e.split("=", 1) for e in args.ensemble)}
    for name, members in ensembles.items():
        unknown = [m for m in members if m not in runs]
        if unknown:
            ap.error(f"--ensemble {name}: {unknown} are not --run names")
    folds = sorted(set(fold_of.values()))

    test, ext = load(runs)
    for x in (test, ext):
        for k in folds:
            x[f"P4 f{k} + REVE f{k}"] = (x[f"P4 f{k}"] + x[f"REVE f{k}"]) / 2
        for r, k in fold_of.items():
            x[f"{r} + REVE f{k}"] = (x[r] + x[f"REVE f{k}"]) / 2
        for name, members in ensembles.items():
            x[name] = x[members].mean(axis=1)
            x[f"{name} + REVEens"] = (x[name] + x[fc.REVEENS]) / 2
    alias = {"P4": f"P4 f{args.fold}", "REVE": f"REVE f{args.fold}", "P4ens": fc.P4ENS, "REVEens": fc.REVEENS,
             **{f"{m}@{k}": f"{m} f{k}" for m in ("P4", "REVE") for k in fc.FOLDS}, **{r: r for r in runs}}
    contrasts = []
    for text in args.contrast:
        if text.count(":") != 1:
            ap.error(f"--contrast {text!r}: expected A+B:C+D")
        new, ref = ([n.strip() for n in side.split("+")] for side in text.split(":"))
        contrasts.append((mean_column((test, ext), new, alias), mean_column((test, ext), ref, alias)))
    units = tr.sets(test, ext)
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)

    for k in folds:                                  # each run against the P4 / REVE model of its own fold
        p4, reve, mine = f"P4 f{k}", f"REVE f{k}", [r for r in runs if fold_of[r] == k]
        pair, tag = f"{p4} + {reve}", f"_f{k}" if len(folds) > 1 else ""
        single = table(units, [p4, reve] + mine, mine, p4)
        show(f"Single models of fold {k}", single, [p4, reve] + mine, mine)
        single.to_csv(os.path.join(args.out, f"single{tag}.csv"))

        paired = [f"{r} + {reve}" for r in mine]
        with_reve = table(units, [pair] + paired, paired, pair)
        show(f"Averaged with the REVE model of fold {k}", with_reve, [pair] + paired, paired)
        with_reve.to_csv(os.path.join(args.out, f"pair_with_reve{tag}.csv"))

        corr = test[[p4, reve] + mine].sub(test["age"], axis=0).corr()
        print(f"\n== Test split, fold {k}: correlation of the signed errors")
        print(corr.round(3).to_string())
        corr.to_csv(os.path.join(args.out, f"error_correlation{tag}.csv"))

    if ensembles:
        names = list(ensembles)
        a = table(units, [fc.P4ENS] + names, names, fc.P4ENS)
        both = [f"{n} + REVEens" for n in names]
        b = table(units, [fc.REVEENS, fc.BOTH] + both, both, fc.BOTH)
        show("Ensembles: " + "; ".join(f"{n} = mean of {len(m)} models" for n, m in ensembles.items()), a,
             [fc.P4ENS] + names, names)
        show("Ensembles averaged with the 5-fold REVE ensemble", b, [fc.REVEENS, fc.BOTH] + both, both)
        every = [fc.P4ENS] + names + [fc.REVEENS, fc.BOTH] + both
        bias = signed(units, every)
        print("\n== Mean signed error (predicted minus real age, years)")
        print(bias.round(2).to_string())
        a.join(b.drop(columns=["n", "People"]), how="outer").join(bias).reindex(a.index).to_csv(
            os.path.join(args.out, "ensemble.csv"))
        bands = tr.band_sets(test, ext[ext.cohort.isin(tr.FOUR)])      # age groups: test split, four pooled cohorts
        for c in fc.EXTERNAL:                                          # ... and of each external cohort
            x = ext[ext.cohort == c]
            bands += [(f"{fc.NAME[c]}|{lab}", x[(x.age >= lo) & (x.age < hi)]) for lo, hi, lab in fc.BANDS]
        ba = table(bands, [fc.P4ENS] + names, names, fc.P4ENS)
        bb = table(bands, [fc.REVEENS, fc.BOTH] + both, both, fc.BOTH)
        band_bias = signed(bands, every)
        show("Ensembles by age group", ba, [fc.P4ENS] + names, names)
        show("Ensembles averaged with the 5-fold REVE ensemble, by age group", bb, [fc.REVEENS, fc.BOTH] + both, both)
        print("\n== Mean signed error by age group (predicted minus real age, years)")
        print(band_bias.round(2).to_string())
        ba.join(bb.drop(columns=["n", "People"]), how="outer").join(band_bias).reindex(ba.index).to_csv(
            os.path.join(args.out, "ensemble_bands.csv"))

    if contrasts:
        rows = []
        for new, ref in contrasts:
            c = table(units, [ref, new], [new], ref)
            show(f"Contrast: {new}", c, [ref, new], [new])
            rows.append(pd.DataFrame({
                "model": new, "reference": ref, "set": c.index, "n": c["n"].values, "People": c["People"].values,
                "MAE": c[new].values, "MAE reference": c[ref].values, "Δ": c[f"Δ {new}"].values,
                "Δ lo": c[f"Δ {new} lo"].values, "Δ hi": c[f"Δ {new} hi"].values}))
        pd.concat(rows, ignore_index=True).to_csv(os.path.join(args.out, "contrasts.csv"), index=False)

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

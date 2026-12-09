"""Does the age-gap covariance penalty (``mil.age_gap_weight``) improve a P4 fold model?

Compares a run trained with the penalty against its control: the same continuation of the fold's P4
run with weight 0 (``scripts/mil_runs/run_local_age_gap.sh``), so the two differ only by the penalty.
Every model is scored on the adult test split and the five external cohorts in the report's units
(``scripts/tech_report_fm_tables.py``: Temple / Harvard by report status, TDBRAIN and Dortmund as
sessions); paired changes carry 95 % intervals from a bootstrap over people.

Models compared (columns of the tables):

* ``P4``            the fold's original P4 run (``fm_compare``'s ``P4 f<fold>``);
* ``control``       ``--control`` as predicted;
* ``penalty``       ``--penalty`` as predicted;
* ``control, recal`` / ``penalty, recal``   the same after a linear recalibration
  ``age = a + b * prediction`` fitted by least squares on the run's own validation fold at its
  selected epoch (``<run>/analysis/val_bag_weights_epoch<best>.parquet``). The recalibration needs no
  training, so it is what the penalty has to beat;
* ``control, mapped``   the control's prediction passed through a cubic fitted on the validation fold
  to reproduce the penalty run's prediction of the same recording (no age is used). If it scores like
  ``penalty``, the penalty changes nothing that a fixed remapping of the control's output could not.

Files written to ``--out`` (aggregates only, sets below the small-cell limits left empty):

* ``sets.csv``   MAE per set and the paired changes penalty - control, penalty - P4, control - P4,
  penalty - (control, recal) and (penalty, recal) - (control, recal);
* ``bands.csv``  the same per age group of the test split, of the four pooled external cohorts and
  of each external cohort;
* ``bias.csv``   per set and model the mean signed error (predicted minus real age) and the slope
  of the error on age, and the change of that slope penalty - control with its interval;
* ``recalibration.csv``   the fitted coefficients and the validation MAE before and after;
* ``mapping.csv``   the cubic of ``control, mapped`` and how closely the two runs' validation
  predictions agree before and after it.

Usage::

    R=/data/runs/heedb/age_gap
    PYTHONPATH=$PWD .venv/bin/python scripts/age_gap_compare.py --fold 0 \\
        --penalty $R/P4AG1_L1/cv/fold_0 --control $R/P4AG0_L1/cv/fold_0 --out docs/data/age_gap_penalty/fold0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feature_pair_compare as fp  # noqa: E402
import tech_report_fm_tables as tr  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

CONTRASTS = [("penalty", "control"), ("penalty", "P4"), ("control", "P4"),
             ("penalty", "control, recal"), ("penalty, recal", "control, recal"), ("penalty", "control, mapped")]
MODELS = ["P4", "control", "penalty", "control, recal", "penalty, recal", "control, mapped"]
MAP_DEGREE = 3


def validation(run_dir: str) -> pd.DataFrame:
    """Recording -> (pred, age) of the run's validation fold at its selected epoch."""
    epoch = int(json.load(open(os.path.join(run_dir, "train_state.json")))["best_epoch"])
    w = pd.read_parquet(os.path.join(run_dir, "analysis", f"val_bag_weights_epoch{epoch:02d}.parquet"),
                        columns=["recording", "alpha", "window_pred", "age"])
    return (w.assign(p=w.alpha * w.window_pred).groupby("recording").agg(pred=("p", "sum"), age=("age", "first"))
            .assign(epoch=epoch))


def recalibration(val: pd.DataFrame) -> tuple[float, float]:
    """(a, b) of the least-squares fit age = a + b * prediction on the validation recordings."""
    b, a = np.polyfit(val.pred, val.age, 1)
    return float(a), float(b)


def mapping(val_control: pd.DataFrame, val_penalty: pd.DataFrame, degree: int = MAP_DEGREE):
    """Polynomial that turns the control's prediction into the penalty run's prediction, fitted by least
    squares on the recordings of the validation fold, and a row describing the fit. Ages are not used."""
    j = val_control[["pred"]].join(val_penalty[["pred"]], lsuffix="_control", rsuffix="_penalty", how="inner")
    if len(j) != len(val_control) or len(j) != len(val_penalty):
        raise ValueError("the two runs scored different validation recordings")
    coef = np.polyfit(j.pred_control, j.pred_penalty, degree)
    mapped = np.polyval(coef, j.pred_control)
    rms = lambda d: float(np.sqrt(np.mean(np.square(d))))  # noqa: E731
    row = {"validation recordings": len(j), "degree": degree,
           **{f"c{k}": float(c) for k, c in zip(range(degree, -1, -1), coef)},
           "correlation of the predictions": float(np.corrcoef(j.pred_control, j.pred_penalty)[0, 1]),
           "RMS difference, as predicted": rms(j.pred_penalty - j.pred_control),
           "RMS difference, mapped": rms(j.pred_penalty - mapped),
           **{f"shift at {a}": float(np.polyval(coef, a) - a) for a in (20, 40, 60, 80)}}
    return coef, row


def slope_sums(s: pd.DataFrame, model: str, cluster: str = "subject"):
    """Per-person sums of (1, age, age^2, error, age * error), from which the slope of the error
    on age follows for any resample of people."""
    age, err = s["age"].to_numpy(float), (s[model] - s["age"]).to_numpy(float)
    _, inv = np.unique(s[cluster].to_numpy(), return_inverse=True)
    cols = np.stack([np.ones_like(age), age, age * age, err, age * err], 1)
    out = np.zeros((inv.max() + 1, 5))
    np.add.at(out, inv, cols)
    return out


def _slope(t):
    n, sx, sxx, sy, sxy = (t[..., k] for k in range(5))
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def slope_change(s: pd.DataFrame, new: str, ref: str, n_boot: int = 2000, seed: int = 0, cluster: str = "subject"):
    """Slope of the error on age (years per year) of ``new`` and ``ref`` on the set, their
    difference and its 95 % interval from a bootstrap over people (the same draws for both)."""
    a, b = slope_sums(s, new, cluster), slope_sums(s, ref, cluster)
    g = len(a)
    counts = np.random.default_rng(seed).multinomial(g, np.full(g, 1.0 / g), size=n_boot).astype(float)
    d = _slope(counts @ a) - _slope(counts @ b)
    return {"slope new": float(_slope(a.sum(0))), "slope ref": float(_slope(b.sum(0))),
            "change": float(_slope(a.sum(0)) - _slope(b.sum(0))),
            "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def comparison(units) -> pd.DataFrame:
    """MAE of ``MODELS`` per unit set and the paired change of each pair of ``CONTRASTS``."""
    out = fc.compare(units, MODELS)
    for new, ref in CONTRASTS:
        c = fc.compare(units, [], deltas=[new], ref=ref)
        key = f"Δ {new} − {ref}"
        out[key], out[key + " lo"], out[key + " hi"] = c[f"Δ {new}"], c[f"Δ {new} lo"], c[f"Δ {new} hi"]
        out[key + " [95 % CI]"] = [fc.fmt_delta(d, lo, hi) if pd.notna(d) else ""
                                   for d, lo, hi in zip(out[key], out[key + " lo"], out[key + " hi"])]
    return out


def bias_table(units) -> pd.DataFrame:
    """Mean signed error and slope of the error on age per set and model; slope change penalty - control."""
    rows = []
    for name, s in units:
        row = {"": name, "n": len(s), "People": s["subject"].nunique()}
        if len(s) >= fc.MIN_N and row["People"] >= fc.MIN_SUBJECTS:
            for m in MODELS:
                row[f"bias {m}"] = float((s[m] - s["age"]).mean())
                row[f"slope {m}"] = fc.bias_fit(s, m)[1]
            c = slope_change(s, "penalty", "control")
            row.update({"slope change": c["change"], "slope change lo": c["lo"], "slope change hi": c["hi"]})
        else:
            row = {"": name}
        rows.append(row)
    return pd.DataFrame(rows).set_index("")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--penalty", required=True, help="fold folder of the run with the penalty")
    ap.add_argument("--control", required=True, help="fold folder of the control (weight 0)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = {"penalty": args.penalty, "control": args.control}
    test, ext = fp.load({k: os.path.join(v, "eval") for k, v in runs.items()}, sessions=False)
    rec, vals = [], {}
    for name, folder in runs.items():
        val = vals[name] = validation(folder)
        a, b = recalibration(val)
        for x in (test, ext):
            x[f"{name}, recal"] = a + b * x[name]
        rec.append({"model": name, "selected epoch": int(val.epoch.iloc[0]), "validation recordings": len(val),
                    "a": a, "b": b, "validation MAE": float((val.pred - val.age).abs().mean()),
                    "validation MAE, recalibrated": float((a + b * val.pred - val.age).abs().mean()),
                    "validation slope": float(np.polyfit(val.age, val.pred - val.age, 1)[0])})
    coef, map_row = mapping(vals["control"], vals["penalty"])
    for x in (test, ext):
        x["P4"] = x[f"P4 f{args.fold}"]
        x["control, mapped"] = np.polyval(coef, x["control"])
    ext = tr.sessions(ext, MODELS, fp.session_meta())
    units = tr.sets(test, ext)
    bands = tr.band_sets(test, ext[ext.cohort.isin(tr.FOUR)])
    for c in fc.EXTERNAL:
        x = ext[ext.cohort == c]
        bands += [(f"{fc.NAME[c]}|{lab}", x[(x.age >= lo) & (x.age < hi)]) for lo, hi, lab in fc.BANDS]

    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    recal = pd.DataFrame(rec)
    recal.to_csv(os.path.join(args.out, "recalibration.csv"), index=False)
    print("== Recalibration fitted on each run's validation fold\n" + recal.round(3).to_string(index=False))
    pd.DataFrame([map_row]).to_csv(os.path.join(args.out, "mapping.csv"), index=False)
    print("\n== Control mapped onto the penalty run (validation fold)\n" + pd.Series(map_row).round(4).to_string())
    for title, sets, file in (("Sets", units, "sets.csv"), ("Age groups", bands, "bands.csv")):
        c = comparison(sets)
        c.to_csv(os.path.join(args.out, file))
        print(f"\n== {title}: MAE (years)\n" + c[["n", "People"] + MODELS].round(2).to_string())
        print(c[[k for k in c if k.endswith("[95 % CI]")]].to_string())
    bias = bias_table(units + [b for b in bands if b[0].split("|")[0] in ("Temple + Harvard",
                                                                          "TDBRAIN, LEMON, Dortmund, SRM")])
    bias.to_csv(os.path.join(args.out, "bias.csv"))
    print("\n== Mean signed error (years) and slope of the error on age (years per year)")
    print(bias.round(3).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Tables of the healthy-anchored brain-age result (docs/healthy_anchored_brain_age.md, Section 6).

Reads the fold folder of the anchored run and of the cascade runs it is compared with, each
scored by ``scripts/status_counterfactual.py`` (``<fold>/<sim>/<split>_status_simulation.parquet``),
and the reference run (a linear-head bag run), and writes aggregate tables to ``--out``:

* ``epochs.csv``           per epoch and run: validation / test age MAE, MAE on the fixed sample of
                           training recordings, status ROC-AUC
* ``gap_<split>.csv``      the adjusted gap of Eq. (4.1) per source, group and prediction (the
                           anchored run's healthy-scale age and calendar-age prediction, each
                           compared run's ``normal`` scenario and factual prediction, the reference
                           run), with subject-bootstrap intervals
* ``gap_diff_<split>.csv`` the same adjusted gap for the *difference* of two predictions on the same
                           recordings (Eq. (6.1)): the healthy-scale age against the reference run,
                           against the run's own calendar-age prediction and against the compared
                           runs' ``normal`` scenario
* ``reference_scale.csv``  MAE of each prediction on the healthy reference recordings, per split and
                           source, and the paired difference to the reference run
* ``paired_mae.csv``       calendar-age MAE of the anchored run against the reference run and the
                           compared runs, per split and subset
* ``class_auc.csv``        ROC-AUC per class, split and source of every run, with E2P's

Aggregates only; cells under 10 recordings or 10 subjects are suppressed.

    python scripts/haba_report.py \\
        --run P4FA_LN_L1=/data/runs/heedb/status_cascade/P4FA_LN_L1/cv/fold_0 \\
        --compare P4FCT_LN_L1=/data/runs/heedb/status_cascade/P4FCT_LN_L1/cv/fold_0:status_sim_gap \\
        --reference P4F_LN_L1=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 \\
        --out docs/data/healthy_anchored
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import status_cascade_report as scr  # noqa: E402
import status_counterfactual as sc  # noqa: E402


def _folder(spec: str):
    """``<fold folder>[:<simulation folder name>]`` -> (fold folder, simulation folder)."""
    folder, _, sim = spec.partition(":")
    return folder, os.path.join(folder, sim or "status_sim")


def predictions(frames: dict, reference: dict, run: str) -> dict:
    """Per split one frame of the anchored run with every prediction to compare as a column
    ``pred_<name>``: its own ``normal`` (healthy-scale age) and ``factual``, the reference run,
    and ``<other>_normal`` / ``<other>_factual`` of each compared run (joined by recording)."""
    out = {}
    for split, df in frames[run].items():
        df = df.join(reference[split].rename("pred_reference"), on="recording")
        for other, by_split in frames.items():
            if other == run:
                continue
            o = by_split[split].set_index("recording")
            df = df.join(o["pred_normal"].rename(f"pred_{other}_normal"), on="recording")
            df = df.join(o["pred_factual"].rename(f"pred_{other}_factual"), on="recording")
        out[split] = df
    return out


def gaps(df: pd.DataFrame, columns: dict, n_boot: int) -> pd.DataFrame:
    """Eq. (4.1) for each prediction column: ``columns`` maps a label to a ``pred_*`` column.
    Long format: family, kind, group, n, n_subjects, age_mean, covered, model, mae, gap, adj, lo, hi."""
    parts = []
    for label, col in columns.items():
        x = df.drop(columns=[c for c in ("pred_factual", "pred_normal", "pred_reference") if c != col],
                    errors="ignore").rename(columns={col: "pred_factual"})
        x = x[np.isfinite(x["pred_factual"])]
        g = sc.brain_age_gap(x, n_boot=n_boot)
        if "suppressed" in g:
            g = g[g["suppressed"] != True]  # noqa: E712
        keep = ["family", "kind", "group", "n", "n_subjects", "age_mean", "covered"]
        g = g[keep + ["mae_factual", "gap_factual", "adj_factual", "adj_factual_lo", "adj_factual_hi"]]
        g.columns = keep + ["mae", "gap", "adj", "lo", "hi"]
        parts.append(g.assign(model=label))
    return pd.concat(parts, ignore_index=True)


def gap_differences(df: pd.DataFrame, pairs: dict, n_boot: int) -> pd.DataFrame:
    """Eq. (6.1): the adjusted gap of prediction A minus that of prediction B on the same
    recordings. Eq. (4.1) is linear in the prediction, so this is Eq. (4.1) applied to
    ``age + (A - B)``; the interval resamples subjects, group and reference together."""
    parts = []
    for label, (a, b) in pairs.items():
        x = df.drop(columns=["pred_factual", "pred_normal", "pred_reference"], errors="ignore")
        x = x.assign(pred_factual=df["age"] + (df[a] - df[b]))
        x = x[np.isfinite(x["pred_factual"])]
        g = sc.brain_age_gap(x, n_boot=n_boot)
        if "suppressed" in g:
            g = g[g["suppressed"] != True]  # noqa: E712
        g = g[["family", "kind", "group", "n", "n_subjects", "adj_factual", "adj_factual_lo", "adj_factual_hi"]]
        g.columns = ["family", "kind", "group", "n", "n_subjects", "diff", "lo", "hi"]
        parts.append(g.assign(contrast=label))
    return pd.concat(parts, ignore_index=True)


def reference_scale(frames: dict, columns: dict, n_boot: int, min_n: int = 10) -> pd.DataFrame:
    """MAE of every prediction on the healthy reference recordings (``reference_mask``), per
    split and source, and the paired difference of the absolute errors to the reference run."""
    rows = []
    for split, df in frames.items():
        inside = sc.reference_mask(df) == 1
        for family in ["all"] + sorted(df["family"].dropna().unique()):
            x = df[inside & ((df["family"] == family) | (family == "all"))]
            if len(x) < min_n or x["subject"].nunique() < min_n:
                continue
            ref = (x["pred_reference"] - x["age"]).abs().to_numpy()
            for label, col in columns.items():
                e = (x[col] - x["age"]).to_numpy()
                ok = np.isfinite(e) & np.isfinite(ref)
                diff, lo, hi = sc._boot(np.abs(e[ok]) - ref[ok], x["subject"].to_numpy()[ok], n_boot)
                rows.append({"split": split, "family": family, "n": int(ok.sum()),
                             "n_subjects": int(x["subject"][ok].nunique()), "age_mean": float(x["age"].mean()),
                             "model": label, "mae": float(np.abs(e[ok]).mean()), "gap": float(e[ok].mean()),
                             "diff_to_reference": diff, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, metavar="NAME=FOLD_FOLDER[:SIM]", help="the anchored run")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME=FOLD_FOLDER[:SIM]",
                    help="a cascade run scored on the same recordings (repeatable)")
    ap.add_argument("--reference", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--class-reference", default="docs/data/e2p_per_class.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, spec = args.run.split("=", 1)
    specs = {run: _folder(spec), **{n: _folder(s) for n, s in (c.split("=", 1) for c in args.compare)}}
    ref_name, ref_dir = args.reference.split("=", 1)
    os.makedirs(args.out, exist_ok=True)

    scr.epochs({ref_name: ref_dir, **{n: f for n, (f, _) in specs.items()}}).round(4).to_csv(
        os.path.join(args.out, "epochs.csv"), index=False)

    frames = {n: {s: pd.read_parquet(os.path.join(sim, f"{s}_status_simulation.parquet")) for s in args.splits}
              for n, (_, sim) in specs.items()}
    reference = {s: sc.reference_predictions(ref_dir, s) for s in args.splits}
    joined = predictions(frames, reference, run)
    others = [n for n in specs if n != run]

    columns = {f"{run} normal": "pred_normal", f"{run} factual": "pred_factual", ref_name: "pred_reference"}
    for o in others:
        columns.update({f"{o} normal": f"pred_{o}_normal", f"{o} factual": f"pred_{o}_factual"})
    pairs = {f"{run} normal - {ref_name}": ("pred_normal", "pred_reference"),
             f"{run} normal - {run} factual": ("pred_normal", "pred_factual"),
             f"{run} factual - {ref_name}": ("pred_factual", "pred_reference")}
    for o in others:
        pairs[f"{run} normal - {o} normal"] = ("pred_normal", f"pred_{o}_normal")
        pairs[f"{o} normal - {ref_name}"] = (f"pred_{o}_normal", "pred_reference")
    for split in args.splits:
        gaps(joined[split], columns, args.n_boot).round(4).to_csv(
            os.path.join(args.out, f"gap_{split}.csv"), index=False)
        gap_differences(joined[split], pairs, args.n_boot).round(4).to_csv(
            os.path.join(args.out, f"gap_diff_{split}.csv"), index=False)

    rs = reference_scale(joined, columns, args.n_boot)
    rs.round(4).to_csv(os.path.join(args.out, "reference_scale.csv"), index=False)

    against = {ref_name: reference}
    for o in others:
        against[o] = {s: frames[o][s].set_index("recording")["pred_factual"] for s in args.splits}
    pm = scr.paired({run: frames[run]}, against, args.n_boot)
    pm.round(4).to_csv(os.path.join(args.out, "paired_mae.csv"), index=False)

    e2p = pd.read_csv(args.class_reference)
    e2p = e2p[e2p["run"] == e2p["run"].iloc[0]][["split", "dataset", "target", "roc_auc"]]
    e2p = e2p.rename(columns={"roc_auc": "roc_auc_ref"})        # the gate class has no row there
    cls = pd.concat([sc.class_metrics(frames[n], run=n)[["run", "split", "dataset", "target", "known", "positives",
                                                         "roc_auc", "pr_auc"]] for n in specs], ignore_index=True)
    cls = cls.merge(e2p, on=["split", "dataset", "target"], how="left")
    cls["roc_auc_diff"] = cls["roc_auc"] - cls["roc_auc_ref"]
    cls = cls[cls["positives"] >= 20]                            # too few positives for a stable ROC-AUC
    cls.round(4).to_csv(os.path.join(args.out, "class_auc.csv"), index=False)

    pd.set_option("display.width", 240)
    print("== calendar-age MAE of the anchored run against the other runs (years)")
    print(pm.round(3).to_string(index=False))
    print("\n== healthy reference recordings: MAE per prediction")
    print(rs.round(3).to_string(index=False))
    g = pd.read_csv(os.path.join(args.out, "gap_test.csv"))
    print("\n== test, adjusted gap per diagnosis group, Harvard (years)")
    print(g[(g["family"] == "harvard") & g["kind"].isin(["reference", "pathology"])]
          .pivot(index=["kind", "group", "n"], columns="model", values="adj").round(2).to_string())


if __name__ == "__main__":
    main()

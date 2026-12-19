#!/usr/bin/env python
"""Tables of the status-cascade results (docs/status_cascade.md, Section 6).

Reads the fold folders of cascade runs after ``scripts/status_counterfactual.py``
has scored them (``<fold>/status_sim/``, ``<fold>/log.txt``) and the reference
run (a linear-head bag run: ``log.txt`` + ``analysis/*_bag_weights_epoch*.parquet``)
and writes aggregate tables to ``--out``:

* ``epochs.csv``        per epoch and run: validation / test age MAE, the MAE on the fixed
                        sample of training recordings (``train_eval``), status ROC-AUC
* ``paired_mae.csv``    age MAE of each run against the reference on the same recordings,
                        per split and subset (source, report status), subject bootstrap;
                        and each later run against the first
* ``status_head.csv``   status ROC-AUC / PR-AUC per run, split and source, with E2P's
* ``class_auc_test.csv``  ROC-AUC per class on the test split, per run, with E2P's
* ``shift_<split>.csv`` mean shift in predicted age per scenario and group, per run
* ``label_gain.csv``    age MAE with the known labels fed to the age head against the model
                        as scored, per run, split and subset

Aggregates only; cells the simulation suppressed (under 10 recordings or subjects)
stay suppressed.

    python scripts/status_cascade_report.py \\
        --run P4FC_LN_L1=/data/runs/heedb/status_cascade/P4FC_LN_L1/cv/fold_0 \\
        --run P4FCT_LN_L1=/data/runs/heedb/status_cascade/P4FCT_LN_L1/cv/fold_0 \\
        --reference P4F_LN_L1=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 \\
        --out docs/data/status_cascade
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import status_counterfactual as sc  # noqa: E402

EPOCH_KEYS = {"val_mae": "val_mae", "test_mae": "test_mae", "train_eval_mae": "train_eval_mae",
              "val_status_auc": "val_abnormal_roc_auc", "test_status_auc": "test_abnormal_roc_auc",
              "val_group_auc": "val_pathology_macro_roc_auc", "test_group_auc": "test_pathology_macro_roc_auc"}


def epochs(runs: dict) -> pd.DataFrame:
    """One row per (run, epoch) from each run's ``log.txt`` (one JSON object per epoch)."""
    rows = []
    for name, folder in runs.items():
        for line in open(os.path.join(folder, "log.txt")):
            if line.strip():
                r = json.loads(line)
                rows.append({"run": name, "epoch": int(r["epoch"]),
                             **{k: r[v] for k, v in EPOCH_KEYS.items() if v in r}})
    return pd.DataFrame(rows)


def subsets(df: pd.DataFrame) -> dict:
    """Boolean masks of the subsets a paired comparison is reported for."""
    status = df["true_status_abnormal"]
    out = {"all": np.ones(len(df), bool)}
    for fam in sorted(df["family"].dropna().unique()):
        out[fam] = (df["family"] == fam).to_numpy()
    out.update({"normal report": (status == 0).to_numpy(), "abnormal report": (status == 1).to_numpy(),
                "no report": status.isna().to_numpy()})
    return out


def paired(frames: dict, reference: dict, n_boot: int, min_n: int = 10) -> pd.DataFrame:
    """``frames[run][split]`` = simulation frame; ``reference[name][split]`` = recording
    predictions (Series). Rows: run, against, split, subset, n and Eq. (3.2) with its interval."""
    rows = []
    for run, by_split in frames.items():
        for against, ref_by_split in reference.items():
            if against == run:
                continue
            for split, df in by_split.items():
                for subset, mask in subsets(df).items():
                    x = df[mask]
                    if len(x) < min_n or x["subject"].nunique() < min_n:
                        continue
                    r = sc.paired_mae(x, ref_by_split[split], n_boot)
                    rows.append({"run": run, "against": against, "split": split, "subset": subset, **r})
    return pd.DataFrame(rows)


def label_gain(frames: dict, n_boot: int, min_n: int = 10) -> pd.DataFrame:
    """Age MAE with the known labels as the status input (scenario ``label``) against the
    model as scored (``factual``), per run, split and subset (:func:`subsets` plus each
    diagnosis group): the difference of the absolute errors with a subject-bootstrap interval."""
    rows = []
    for run, by_split in frames.items():
        for split, df in by_split.items():
            sets = dict(subsets(df))
            for c in [c[len("true_"):] for c in df.columns if c.startswith("true_")][1:]:
                sets[c] = (df[f"true_{c}"] == 1).to_numpy()
            for subset, mask in sets.items():
                x = df[mask]
                if len(x) < min_n or x["subject"].nunique() < min_n:
                    continue
                ef, el = (x["pred_factual"] - x["age"]).abs().to_numpy(), (x["pred_label"] - x["age"]).abs().to_numpy()
                diff, lo, hi = sc._boot(el - ef, x["subject"].to_numpy(), n_boot)
                rows.append({"run": run, "split": split, "subset": subset, "n": len(x), "mae_factual": float(ef.mean()),
                             "mae_label": float(el.mean()), "diff": diff, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def shifts(folders: dict, split: str) -> pd.DataFrame:
    """The runs' ``<split>_status_shift.csv`` stacked, with the group's own scenario as
    ``shift_own`` for diagnosis-group rows."""
    parts = []
    for run, folder in folders.items():
        t = pd.read_csv(os.path.join(folder, "status_sim", f"{split}_status_shift.csv"))
        if "suppressed" in t:
            t = t[t["suppressed"] != True]  # noqa: E712
        for suffix in ("", "_lo", "_hi"):
            t[f"shift_own{suffix}"] = [r.get(f"shift_{r['group']}{suffix}", np.nan) if r["kind"] == "pathology"
                                       else np.nan for _, r in t.iterrows()]
        keep = ["family", "kind", "group", "n", "n_subjects", "age_mean", "prob_status", "mae_factual", "gap_factual"]
        keep += [f"shift_{s}{x}" for s in ("normal", "abnormal", "label", "own") for x in ("", "_lo", "_hi")]
        parts.append(t[[c for c in keep if c in t]].assign(run=run))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=FOLD_FOLDER")
    ap.add_argument("--reference", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--class-reference", default="docs/data/e2p_per_class.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = dict(item.split("=", 1) for item in args.run)
    ref_name, ref_dir = args.reference.split("=", 1)
    os.makedirs(args.out, exist_ok=True)

    ep = epochs({ref_name: ref_dir, **runs})
    ep.round(4).to_csv(os.path.join(args.out, "epochs.csv"), index=False)

    frames = {run: {s: pd.read_parquet(os.path.join(folder, "status_sim", f"{s}_status_simulation.parquet"))
                    for s in args.splits} for run, folder in runs.items()}
    reference = {ref_name: {s: sc.reference_predictions(ref_dir, s) for s in args.splits}}
    first = next(iter(runs))                                     # later runs also against the first
    reference[first] = {s: frames[first][s].set_index("recording")["pred_factual"] for s in args.splits}
    pm = paired(frames, reference, args.n_boot)
    pm.round(4).to_csv(os.path.join(args.out, "paired_mae.csv"), index=False)

    e2p = pd.read_csv(args.class_reference)
    cls = []
    for run, folder in runs.items():
        t = sc.class_metrics(frames[run], run=run)
        cls.append(sc.against_class_reference(t, e2p).assign(run=run))
    cls = pd.concat(cls, ignore_index=True)
    status = cls[cls["target"] == "status_abnormal"]
    status.round(4).to_csv(os.path.join(args.out, "status_head.csv"), index=False)
    test = cls[(cls["split"] == "test") & (cls["dataset"] == "all")]
    wide = test.pivot(index="target", columns="run", values="roc_auc")[list(runs)]
    wide = wide.join(test.drop_duplicates("target").set_index("target")[["known", "positives", "roc_auc_ref"]])
    wide = wide.loc[[t for t in test["target"].drop_duplicates()]]
    wide = wide[wide["positives"] >= 20]                         # too few positives for a stable ROC-AUC
    wide.round(4).to_csv(os.path.join(args.out, "class_auc_test.csv"))
    lg = label_gain(frames, args.n_boot)
    lg.round(4).to_csv(os.path.join(args.out, "label_gain.csv"), index=False)

    for split in args.splits:
        shifts(runs, split).round(4).to_csv(os.path.join(args.out, f"shift_{split}.csv"), index=False)

    pd.set_option("display.width", 220)
    print("== paired age MAE (years)")
    print(pm.round(3).to_string(index=False))
    print("\n== status head")
    print(status[["run", "split", "dataset", "known", "positives", "roc_auc", "pr_auc", "roc_auc_ref", "roc_auc_diff"]]
          .round(3).to_string(index=False))
    print("\n== age MAE with the known labels as the status input")
    print(lg[lg["split"] == "test"].round(3).to_string(index=False))
    print("\n== ROC-AUC per class, test split")
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()

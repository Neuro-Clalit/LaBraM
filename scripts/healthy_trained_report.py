#!/usr/bin/env python
"""Age gap per pathology group of a model trained on healthy-like recordings only
(``data.train_filter_targets``; docs/healthy_trained_age.md), against the model of
the same recipe trained on every recording.

Both models are bag runs with a linear head on the same CV fold, so their recording
predictions come from the bag-weight parquets the training loop wrote
(``<fold folder>/analysis/<split>_bag_weights_epoch<e>.parquet``); no GPU is needed.
The validation fold and the test split hold every recording, patients included, and
neither model trained on them.

Per split it writes into ``--out``:

* ``mae_<split>.csv``       age MAE and mean gap (prediction - age) of both models per subset
                            (healthy-like = the training population's rule on held-out
                            recordings, its parts, and everything outside it), with the paired
                            MAE difference and its 95 % interval over people;
* ``groups_<split>.csv``    per source and group (reference classes, every diagnosis group,
                            dementia / stroke per age range): the gap as predicted and the gap
                            against the healthy curve of the source (Eq. (2.3) of
                            docs/healthy_scale_followup.md), for both models and for their
                            difference on the same recordings;
* ``contrasts_<split>.csv`` dementia / stroke against other groups of the same source, sex and
                            whole-year age (Eq. (2.4) there), both models;
* ``bands_<split>.csv``     the mean gap per age band among healthy-like recordings and among the
                            others, both models (how far each compresses the age range).

Small cells are suppressed. The epoch of each run is the one with the lowest validation MAE on
the healthy-like recordings (``--select all``: on every validation recording, as the training
loop selects).

    python scripts/healthy_trained_report.py --run P4FH_LN_L1=<fold folder> \\
        --reference P4F_LN_L1=<fold folder> --out docs/data/healthy_trained
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import healthy_scale_report as hsr  # noqa: E402
import status_counterfactual as sc  # noqa: E402
from labram.data.window_selection import healthy_like_stems  # noqa: E402
from labram.eval import healthy_scale as hs  # noqa: E402

BANDS = (18, 30, 40, 50, 60, 70, 80, 200)


def recording_predictions(path: str) -> pd.DataFrame:
    """recording -> ``pred`` and ``age`` (years) of one bag-weight parquet of a linear-head run."""
    d = pd.read_parquet(path)
    return d.assign(w=d.alpha * d.window_pred).groupby("recording").agg(pred=("w", "sum"), age=("age", "first"))


def best_epoch(run_dir: str, keep=None) -> str:
    """The epoch (as written in the file names) with the lowest validation MAE, over the
    recordings in ``keep`` when given."""
    files = sorted(glob.glob(os.path.join(run_dir, "analysis", "val_bag_weights_epoch*.parquet")))
    if not files:
        raise FileNotFoundError(f"no analysis/val_bag_weights_epoch*.parquet under {run_dir}")
    mae = {}
    for path in files:
        p = recording_predictions(path)
        if keep is not None:
            p = p[p.index.isin(keep)]
        mae[path] = float((p.pred - p.age).abs().mean())
    return re.search(r"epoch(\d+)", os.path.basename(min(mae, key=mae.get))).group(1)


def split_frame(runs: dict, split: str, healthy_like: set, select_on_healthy: bool = True) -> pd.DataFrame:
    """One row per recording both runs scored on ``split``: the cohort columns of
    ``healthy_scale_report.cohort_frame``, one prediction column per run and ``healthy_like``."""
    cols, epochs = {}, {}
    for name, folder in runs.items():
        epochs[name] = best_epoch(folder, healthy_like if select_on_healthy else None)
        cols[name] = recording_predictions(
            os.path.join(folder, "analysis", f"{split}_bag_weights_epoch{epochs[name]}.parquet"))["pred"]
    pred = pd.concat(cols, axis=1, join="inner")
    x = hsr.cohort_frame(pred.index).join(pred, on="recording")
    x = x[x["age"] >= 18].reset_index(drop=True)
    x["healthy_like"] = x["recording"].isin(healthy_like)
    x.attrs["epochs"] = epochs
    return x


def subsets(x: pd.DataFrame, allow) -> dict:
    """name -> mask: the training population's rule and its parts on held-out recordings."""
    hl = x["healthy_like"].to_numpy()
    status = x["true_status_abnormal"].to_numpy(float)
    allowed = np.zeros(len(x), bool)
    for g in allow:
        allowed |= (x[f"true_{g}"] == 1).to_numpy()
    return {"all": np.ones(len(x), bool), "healthy-like (as trained)": hl,
            "  normal report, no diagnosis": hl & (status == 0) & ~allowed,
            "  no report, no diagnosis": hl & np.isnan(status) & ~allowed,
            "  allowed diagnosis only": hl & allowed,
            "outside (not trained on)": ~hl, "  abnormal report": status == 1}


def mae_table(x: pd.DataFrame, run: str, ref: str, allow, n_boot: int, min_n: int = 10, min_subjects: int = 10):
    rows = []
    for family in ["all"] + sorted(x["family"].dropna().unique()):
        fam = np.ones(len(x), bool) if family == "all" else (x["family"] == family).to_numpy()
        for name, mask in subsets(x, allow).items():
            d = x[mask & fam]
            if len(d) < min_n or d["subject"].nunique() < min_subjects:
                continue                                            # small cell: not reported
            sub = d["subject"].to_numpy()
            ea, eb = (d[ref] - d["age"]).abs().to_numpy(), (d[run] - d["age"]).abs().to_numpy()
            diff, lo, hi = sc._boot(eb - ea, sub, n_boot)
            rows.append({"family": family, "subset": name, "n": len(d), "people": d["subject"].nunique(),
                         "age": float(d["age"].mean()), f"mae_{ref}": float(ea.mean()), f"mae_{run}": float(eb.mean()),
                         "mae_diff": diff, "mae_diff_lo": lo, "mae_diff_hi": hi,
                         f"gap_{ref}": float((d[ref] - d["age"]).mean()), f"gap_{run}": float((d[run] - d["age"]).mean())})
    return pd.DataFrame(rows)


def group_tables(x: pd.DataFrame, run: str, ref: str, n_boot: int) -> pd.DataFrame:
    """Gap per source and group for both models, and the adjusted gap of their difference."""
    t = hsr.group_table(x, [ref, run], n_boot)
    masks = hsr.group_masks(x)
    d = hsr._drop_suppressed(hs.curve_adjusted_gap(x.assign(_diff=x[run] - x[ref]), "_diff", masks, x["ref"] == 1,
                                                   n_boot=n_boot, subtract_age=False))
    d.insert(0, "model", f"{run} - {ref}")
    return pd.concat([t, d], ignore_index=True)


def band_table(x: pd.DataFrame, run: str, ref: str, min_n: int = 30, min_subjects: int = 10) -> pd.DataFrame:
    rows = []
    for family in sorted(x["family"].dropna().unique()):
        for name, mask in (("healthy-like", x["healthy_like"]), ("outside", ~x["healthy_like"])):
            for lo, hi in zip(BANDS[:-1], BANDS[1:]):
                d = x[(x["family"] == family) & mask & (x["age"] >= lo) & (x["age"] < hi)]
                if len(d) < min_n or d["subject"].nunique() < min_subjects:
                    continue
                rows.append({"family": family, "subset": name, "band": sc.band_label(lo, hi), "n": len(d),
                             f"gap_{ref}": float((d[ref] - d["age"]).mean()),
                             f"gap_{run}": float((d[run] - d["age"]).mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, metavar="NAME=FOLD_FOLDER", help="the healthy-trained run")
    ap.add_argument("--reference", required=True, metavar="NAME=FOLD_FOLDER", help="the same recipe on every recording")
    ap.add_argument("--cohort", default=hsr.COHORT)
    ap.add_argument("--targets", default="multitask_targets_v2.npz")
    ap.add_argument("--allow", nargs="*", default=["headache_disorders"])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--select", choices=["healthy", "all"], default="healthy")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hsr.COHORT, hsr.TARGETS = args.cohort, args.targets
    (run, run_dir), (ref, ref_dir) = args.run.split("=", 1), args.reference.split("=", 1)
    healthy_like = healthy_like_stems(os.path.join(args.cohort, args.targets), args.allow)
    for split in args.splits:
        x = split_frame({ref: ref_dir, run: run_dir}, split, healthy_like, args.select == "healthy")
        print(f"\n== {split}: {len(x)} adult recordings, {x['subject'].nunique()} people, "
              f"{int(x['healthy_like'].sum())} healthy-like; epochs {x.attrs['epochs']}")
        mae = mae_table(x, run, ref, args.allow, args.n_boot)
        mae.to_csv(os.path.join(args.out, f"mae_{split}.csv"), index=False)
        print(mae[mae["family"] == "all"].drop(columns=["family", "people"]).round(2).to_string(index=False))
        groups = group_tables(x, run, ref, args.n_boot)
        groups.to_csv(os.path.join(args.out, f"groups_{split}.csv"), index=False)
        hsr.contrast_table(x, [ref, run], args.n_boot).to_csv(os.path.join(args.out, f"contrasts_{split}.csv"), index=False)
        band_table(x, run, ref).to_csv(os.path.join(args.out, f"bands_{split}.csv"), index=False)
        if len(groups):
            wide = groups.pivot_table(index=["family", "group", "n", "age"], columns="model", values=["gap", "adj"])
            wide.columns = [f"{a} {b}" for a, b in wide.columns]
            print("gap = prediction - age; adj = gap against the healthy curve of the source (years)")
            print(wide.round(2).reset_index().to_string(index=False))


if __name__ == "__main__":
    main()

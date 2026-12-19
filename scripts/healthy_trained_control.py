#!/usr/bin/env python
"""Control for a run trained on healthy-like recordings only (docs/healthy_trained_age.md,
Section 8): a training set of the same size drawn at random from ALL training recordings.

The healthy-trained run differs from the all-recordings run in who it trains on and in how
many recordings it trains on. The control keeps the number and changes nothing else: per
source (Harvard / Temple) and age band it draws as many training recordings of the fold as
the healthy-like rule keeps there, without looking at report or diagnosis.

The draw is written as a target file for ``data.train_filter_targets`` with one class,
``subset/excluded`` (1 = a training recording of the fold that was not drawn, 0 = every other
recording), so the existing train filter trains on exactly the drawn recordings with
``data.train_filter_allow=[]``; no training code changes.

    python scripts/healthy_trained_control.py --fold 0 \\
        --cv-split /data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json \\
        --out /data/runs/heedb/healthy_trained/control/train_control_fold0_seed0.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from labram.data.dataset_groups import dataset_family  # noqa: E402
from labram.data.window_selection import healthy_like_stems  # noqa: E402
from labram.eval.window_confidence import subject_of  # noqa: E402

COHORT = "/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1"
BAND_EDGES = (30, 40, 50, 60, 70, 80)                      # bands: <30, 30-39, ..., 70-79, 80+
BAND_NAMES = ("18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+")
EXCLUDED = "subset/excluded"


def fold_training_frame(cohort_dir: str, cv_split: str, fold: int) -> pd.DataFrame:
    """The training recordings of CV fold ``fold`` (pool = every split but test; fold ``fold``
    is the validation fold): ``stem``, ``family``, ``age``, ``band``."""
    c = pd.read_parquet(os.path.join(cohort_dir, "cohort.parquet"))
    with open(cv_split) as f:
        folds = json.load(f)["folds"]
    train_groups = set()
    for entry in folds:
        if entry["fold"] != fold:
            train_groups |= set(entry["groups"])
    pool = c[c["split"] != "test"]
    t = pool[[subject_of(str(s)) in train_groups for s in pool["stem"]]].copy()
    t["family"] = [dataset_family(k) for k in t["corpus"]]
    t["band"] = np.digitize(t["age"].to_numpy(float), BAND_EDGES)
    return t[["stem", "family", "age", "band"]].reset_index(drop=True)


def draw_matched(train: pd.DataFrame, kept: np.ndarray, seed: int = 0) -> np.ndarray:
    """A boolean mask over ``train``: per source and age band as many recordings as ``kept``
    marks there, drawn at random without replacement from all recordings of that cell."""
    rng = np.random.default_rng(seed)
    kept = np.asarray(kept, bool)
    drawn = np.zeros(len(train), bool)
    cell = train["family"].astype(str) + "|" + train["band"].astype(str)
    for name in sorted(cell.unique()):                       # sorted: the draw does not depend on row order of cells
        rows = np.flatnonzero((cell == name).to_numpy())
        drawn[rng.choice(rows, size=int(kept[rows].sum()), replace=False)] = True
    return drawn


def write_filter_file(path: str, all_stems, excluded_stems) -> None:
    """A target file the train filter reads: ``subset/excluded`` = 1 for ``excluded_stems``."""
    stems = np.array([str(s) for s in all_stems])
    targets = np.isin(stems, list(excluded_stems)).astype(np.float32)[:, None]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, stems=stems, targets=targets, names=np.array([EXCLUDED]))


def summary(train: pd.DataFrame, kept: np.ndarray, drawn: np.ndarray) -> pd.DataFrame:
    """Recordings per source and age band: all, healthy-like, drawn, and in both."""
    t = train.assign(kept=kept, drawn=drawn, both=kept & drawn)
    out = t.groupby(["family", "band"]).agg(all=("stem", "size"), healthy_like=("kept", "sum"), drawn=("drawn", "sum"),
                                              both=("both", "sum")).reset_index()
    out["band"] = [BAND_NAMES[b] for b in out["band"]]
    return out


def population(train: pd.DataFrame, sets: dict, targets_path: str, allow=("headache_disorders",)) -> pd.DataFrame:
    """Who is in each training set (name -> mask over ``train``), per source and together: recordings
    by report status, with a diagnosis group other than the allowed ones, with dementia or stroke, and
    the age."""
    with np.load(targets_path) as z:
        names = [str(n) for n in z["names"]]
        labels = pd.DataFrame(z["targets"], index=[str(s) for s in z["stems"]], columns=names).reindex(train["stem"])
    status = labels["status_abnormal"].to_numpy(float)
    allowed = {f"pathology/{a}" for a in allow}
    other = [n for n in names if n.startswith("pathology/") and n not in allowed]
    any_dx = (labels[other] == 1).any(axis=1).to_numpy()
    rows = []
    for name, mask in sets.items():
        for family in (*sorted(train["family"].unique()), "both"):
            m = np.asarray(mask, bool) & ((train["family"] == family).to_numpy() | (family == "both"))
            age = train["age"].to_numpy(float)[m]
            rows.append({"set": name, "family": family, "n": int(m.sum()), "normal_report": int((status[m] == 0).sum()),
                         "abnormal_report": int((status[m] == 1).sum()), "no_report": int(np.isnan(status[m]).sum()),
                         "other_diagnosis": int(any_dx[m].sum()),
                         **{g: int((labels[f"pathology/{g}"].to_numpy()[m] == 1).sum())
                            for g in ("dementia", "stroke") if f"pathology/{g}" in names},
                         "age_mean": float(age.mean()), "age_sd": float(age.std())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort", default=COHORT)
    ap.add_argument("--cv-split", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--targets", default="multitask_targets_v2.npz", help="the labels the healthy-like rule reads")
    ap.add_argument("--allow", nargs="*", default=["headache_disorders"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="the filter file (.npz); <out>_summary.csv (counts per source and age "
                                                 "band) and <out>_population.csv (who is in each set) are written next to it")
    args = ap.parse_args()
    train = fold_training_frame(args.cohort, args.cv_split, args.fold)
    kept = train["stem"].isin(healthy_like_stems(os.path.join(args.cohort, args.targets), args.allow)).to_numpy()
    drawn = draw_matched(train, kept, args.seed)
    all_stems = pd.read_parquet(os.path.join(args.cohort, "cohort.parquet"))["stem"]
    write_filter_file(args.out, all_stems, train["stem"][~drawn])
    back = healthy_like_stems(args.out)                      # what the train filter will keep
    assert set(train["stem"][drawn]) == back & set(train["stem"]), "the filter file does not give the draw back"
    table = summary(train, kept, drawn)
    table.to_csv(os.path.splitext(args.out)[0] + "_summary.csv", index=False)
    print(table.to_string(index=False))
    who = population(train, {"all training": np.ones(len(train), bool), "healthy-like": kept, "control": drawn},
                     os.path.join(args.cohort, args.targets), args.allow)
    who.to_csv(os.path.splitext(args.out)[0] + "_population.csv", index=False)
    print(who.to_string(index=False))
    age = train["age"].to_numpy(float)
    print(f"fold {args.fold}: {len(train)} training recordings, {int(kept.sum())} healthy-like, {int(drawn.sum())} drawn "
          f"({int((kept & drawn).sum())} in both); mean age all {age.mean():.2f}, healthy-like {age[kept].mean():.2f}, "
          f"drawn {age[drawn].mean():.2f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

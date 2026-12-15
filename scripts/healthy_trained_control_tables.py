#!/usr/bin/env python
"""The control of a healthy-trained run (docs/healthy_trained_age.md, Section 8): how much of the
difference between the healthy-trained run H and the all-recordings run P comes from the smaller
training set, and how much from the training population.

The control R is the recipe of H on as many training recordings, drawn at random from all of them
(scripts/healthy_trained_control.py). On the same held-out recordings every paired difference then
splits into two parts (Eq. (8.2) of the doc):

    H - P   =   (R - P)   +   (H - R)
    total       amount        population

scripts/healthy_trained_tables.py writes each of the three comparisons into a folder of its own.
This script joins them per held-out set (`val`, `test`, `pooled`):

    decomposition_mae_<set>.csv            MAE of the three models and the three paired differences
    decomposition_groups_<set>.csv         gap against the healthy curve per group, and its three parts
    decomposition_report_status_<set>.csv  the same by report status and diagnosis
    decomposition_contrasts_<set>.csv      matched contrasts (dementia / stroke against others)

and adds what needs the three runs together:

    status_contrasts_<set>.csv   matched contrast between report-status groups (Eq. (8.3))
    age_contrasts_<set>.csv      dementia / stroke against other patients, below 70 and from 70 on
    slopes_<set>.csv, bands_<set>.csv   slope / spread among the reference, mean gap per age band
    levels.csv                   mean gap per source and epoch on the validation fold
    epochs.csv                   the logged MAE per epoch of the three runs

    python scripts/healthy_trained_control_tables.py \\
        --healthy P4FH_LN_L1=<fold folder> --control P4FR_LN_L1=<fold folder> --reference P4F_LN_L1=<fold folder> \\
        --total docs/data/healthy_trained --population docs/data/healthy_trained/vs_control \\
        --amount docs/data/healthy_trained/control_vs_all --out docs/data/healthy_trained/control

Aggregates only; cells under 10 recordings or 10 people are left out by the functions used.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import healthy_scale_report as hsr  # noqa: E402
import healthy_trained_report as ht  # noqa: E402
import healthy_trained_tables as tables  # noqa: E402
from labram.data.window_selection import healthy_like_stems  # noqa: E402
from labram.eval import healthy_scale as hs  # noqa: E402

PARTS = ("amount", "population", "total")
STATUS_PAIRS = (("abnormal report", "normal report"), ("no report", "normal report"), ("abnormal report", "no report"))
AGE_RANGES = ((18, 70), (70, 200))                       # target groups below 70 and from 70 on
SETS = ("val", "test", "pooled")


def _read(folder: str, name: str, split: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(folder, f"{name}_{split}.csv"))


def _interval(frame: pd.DataFrame, keys, value: str, part: str) -> pd.DataFrame:
    """``value`` / ``value_lo`` / ``value_hi`` of ``frame`` renamed to ``part`` / ``part_lo`` / ``part_hi``."""
    cols = {value: part, f"{value}_lo": f"{part}_lo", f"{value}_hi": f"{part}_hi"}
    return frame[list(keys) + list(cols)].rename(columns=cols)


def join_mae(folders: dict, models, split: str) -> pd.DataFrame:
    """MAE and mean gap of the three models per subset, with the paired MAE difference of each part."""
    ref, control, run = models
    frames = {part: _read(folders[part], "mae", split) for part in PARTS}
    keys = ["family", "subset"]
    out = frames["total"][keys + ["n", "people", "age", f"mae_{ref}", f"gap_{ref}"]]
    out = out.merge(frames["amount"][keys + [f"mae_{control}", f"gap_{control}"]], on=keys, sort=False)
    out = out.merge(frames["total"][keys + [f"mae_{run}", f"gap_{run}"]], on=keys, sort=False)
    for part in PARTS:
        out = out.merge(_interval(frames[part], keys, "mae_diff", part), on=keys, sort=False)
    return out


def join_groups(folders: dict, models, split: str, name: str = "groups") -> pd.DataFrame:
    """Gap against the healthy curve of the three models per group, with the paired difference of each part."""
    ref, control, run = models
    frames = {part: _read(folders[part], name, split) for part in PARTS}
    keys = ["family", "group"]
    total, amount = frames["total"], frames["amount"]
    out = total[total["model"] == ref][keys + ["n", "people", "age"]]
    for model, frame in ((ref, total), (control, amount), (run, total)):
        f = frame[frame["model"] == model][keys + ["gap", "adj", "adj_lo", "adj_hi", "d", "sd_ref"]]
        out = out.merge(f.rename(columns={c: f"{c}_{model}" for c in f.columns if c not in keys}), on=keys, sort=False)
    pair = {"amount": f"{control} - {ref}", "population": f"{run} - {control}", "total": f"{run} - {ref}"}
    for part in PARTS:
        f = frames[part]
        out = out.merge(_interval(f[f["model"] == pair[part]], keys, "adj", part), on=keys, how="left", sort=False)
    return out


def join_contrasts(folders: dict, models, split: str) -> pd.DataFrame:
    """Matched contrasts of the three models in years, the paired contrast of each part (Eq. (7.2)) and
    the population part in units of the healthy spread (Eq. (7.1) between H and R)."""
    ref, control, run = models
    keys = ["target", "contrast", "family"]
    std = {part: _read(folders[part], "contrasts_std", split) for part in PARTS}
    out = std["total"][std["total"]["model"] == ref][keys + ["n_target", "people_target", "n_contrast", "covered"]]
    for model, frame in ((ref, std["total"]), (control, std["amount"]), (run, std["total"])):
        f = _interval(frame[frame["model"] == model], keys, "diff", f"years_{model}")
        out = out.merge(f, on=keys, sort=False)
    for part in PARTS:
        diff = _read(folders[part], "contrasts_diff", split)
        out = out.merge(_interval(diff, keys, "diff", part), on=keys, how="left", sort=False)
    f = std["population"]
    out = out.merge(_interval(f[f["model"] == run], keys, "std_vs_plain", "population_std"), on=keys, how="left", sort=False)
    return out


def three_frame(runs: dict, split: str, healthy_like: set) -> pd.DataFrame:
    """One row per adult recording of ``split`` that the three runs scored, one prediction column per run."""
    return ht.split_frame(runs, split, healthy_like)


def status_contrasts(x: pd.DataFrame, models, n_boot: int) -> pd.DataFrame:
    """Matched contrast between report-status groups of the same source, sex and age (Eq. (8.3)): the gap
    of each model in years, and the paired prediction difference of each part."""
    ref, control, run = models
    status = x["true_status_abnormal"].to_numpy(float)
    masks = {"normal report": status == 0, "abnormal report": status == 1, "no report": np.isnan(status)}
    y = x.assign(amount=x[control] - x[ref], population=x[run] - x[control], total=x[run] - x[ref])
    return _contrasts(y, models, [(t, masks[t], c, masks[c], n_boot) for t, c in STATUS_PAIRS])


def _contrasts(y: pd.DataFrame, models, pairs) -> pd.DataFrame:
    """``pairs``: (target name, target mask, contrast name, contrast mask, n_boot)."""
    parts = []
    for target, t, contrast, c, n_boot in pairs:
        for col in (*models, *PARTS):
            r = hsr._drop_suppressed(hs.matched_contrast(y, col, t, c, n_boot=n_boot, subtract_age=col in models))
            r.insert(0, "contrast", contrast)
            r.insert(0, "target", target)
            r.insert(0, "model", col)
            parts.append(r)
    return pd.concat(parts, ignore_index=True)


def age_range_contrasts(x: pd.DataFrame, models, n_boot: int) -> pd.DataFrame:
    """Dementia and stroke against any other patient of the same source, sex and age, for the target
    recordings below 70 and from 70 on: each model in years and the paired difference of each part."""
    ref, control, run = models
    targets, contrasts = hsr.contrast_sets(x)
    age = x["age"].to_numpy(float)
    y = x.assign(amount=x[control] - x[ref], population=x[run] - x[control], total=x[run] - x[ref])
    pairs = [(f"{g} {lo}-{hi - 1}" if hi < 200 else f"{g} {lo}+", targets[g] & (age >= lo) & (age < hi),
              "any other patient", contrasts["any other patient"], n_boot)
             for g in ("dementia", "stroke") for lo, hi in AGE_RANGES]
    return _contrasts(y, models, pairs)


def band_table(x: pd.DataFrame, models, min_n: int = 30) -> pd.DataFrame:
    """Mean gap of each model per source, healthy-like / outside and age band."""
    rows = []
    band = np.digitize(x["age"].to_numpy(float), (30, 40, 50, 60, 70, 80))
    names = ("18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+")
    for family in sorted(x["family"].dropna().unique()):
        for subset, mask in (("healthy-like", x["healthy_like"].to_numpy()), ("outside", ~x["healthy_like"].to_numpy())):
            for b, name in enumerate(names):
                d = x[(x["family"] == family).to_numpy() & mask & (band == b)]
                if len(d) < min_n or d["subject"].nunique() < 10:
                    continue
                rows.append({"family": family, "subset": subset, "band": name, "n": len(d),
                             **{f"gap_{m}": float((d[m] - d["age"]).mean()) for m in models}})
    return pd.DataFrame(rows)


def level_table(runs: dict, first_epoch: int = 9) -> pd.DataFrame:
    """Mean gap (years) per run, epoch and source over the adult recordings of the validation fold."""
    rows, cohort = [], None
    for name, folder in runs.items():
        for path in sorted(glob.glob(os.path.join(folder, "analysis", "val_bag_weights_epoch*.parquet"))):
            epoch = int(re.search(r"epoch(\d+)", os.path.basename(path)).group(1))
            if epoch < first_epoch:
                continue
            p = ht.recording_predictions(path)
            if cohort is None or not p.index.isin(cohort.index).all():
                cohort = hsr.cohort_frame(p.index).set_index("recording")
            family = cohort["family"].reindex(p.index)
            age = cohort["age"].reindex(p.index)                 # the cohort's age: the parquet's is de-normalised float32
            gap = (p["pred"] - age).to_numpy(float)
            for f in sorted(family.dropna().unique()):
                m = (age >= 18).to_numpy() & (family == f).to_numpy()
                rows.append({"run": name, "epoch": epoch, "family": f, "n": int(m.sum()),
                             "gap": float(gap[m].mean()), "mae": float(np.abs(gap[m]).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ markdown
def _ci(r, name, digits=2):
    return tables.ci(r[name], r[f"{name}_lo"], r[f"{name}_hi"], digits)


def _num(v, digits=2, sign=True):
    return "–" if not np.isfinite(v) else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}")


def md_mae(t: pd.DataFrame, models) -> str:
    rows = []
    for _, r in t.iterrows():
        subset = r["subset"].strip() if not r["subset"].startswith("  ") else "– " + r["subset"].strip()
        rows.append([r["family"], subset, f"{int(r['n']):,}", *(f"{r[f'mae_{m}']:.2f}" for m in models),
                     *(_ci(r, part) for part in PARTS)])
    return tables.md(rows, ["Source", "Subset", "n", *(f"MAE {m}" for m in models), *PARTS], left=2)


def md_groups(t: pd.DataFrame, models, family: str, names=None) -> str:
    t = t[t["family"] == family]
    if names is not None:
        t = t.set_index("group").reindex([n for n in names if n in set(t["group"])]).reset_index()
    rows = [[r["group"].replace("_", " "), f"{int(r['n']):,}", *(_num(r[f"adj_{m}"]) for m in models),
             *(_ci(r, part) for part in PARTS)] for _, r in t.iterrows()]
    return tables.md(rows, ["Group", "n", *(f"Adjusted {m}" for m in models), *PARTS])


def md_contrasts(t: pd.DataFrame, models) -> str:
    rows = [[r["family"], r["target"], r["contrast"], f"{int(r['n_target']):,}", *(_num(r[f"years_{m}"]) for m in models),
             *(_ci(r, part) for part in PARTS), _ci(r, "population_std")] for _, r in t.iterrows()]
    return tables.md(rows, ["Source", "Target", "Against", "n target", *(f"Years {m}" for m in models), *PARTS,
                            "population, σ units"], left=3)


def md_status(t: pd.DataFrame, models) -> str:
    w = t.set_index(["family", "target", "contrast", "model"])
    rows = []
    for family, target, contrast in dict.fromkeys(zip(t["family"], t["target"], t["contrast"])):
        get = lambda col: w.loc[(family, target, contrast, col)]            # noqa: E731
        first = get(models[0])
        rows.append([family, target, contrast, f"{int(first['n_target']):,}", f"{int(first['n_contrast']):,}",
                     *(_ci(get(m), "diff") for m in models), *(_ci(get(part), "diff") for part in PARTS)])
    return tables.md(rows, ["Source", "Target", "Against", "n target", "n against", *(f"Years {m}" for m in models), *PARTS],
                     left=3)


def md_epochs(e: pd.DataFrame, models) -> str:
    w = e.pivot_table(index="epoch", columns="run", values=["val_mae", "test_mae", "train_eval_mae"])
    rows = []
    for ep in sorted(w.index):
        def v(key, run):
            x = w.get((key, run), pd.Series(dtype=float)).get(ep, np.nan)
            return f"{x:.2f}" if np.isfinite(x) else "–"
        rows.append([int(ep), *(v(k, m) for k in ("val_mae", "test_mae", "train_eval_mae") for m in models)])
    return tables.md(rows, ["Epoch", *(f"{k}, {m}" for k in ("val", "test", "train sample") for m in models)])


def md_levels(levels: pd.DataFrame, models) -> str:
    w = levels.pivot_table(index="epoch", columns=["family", "run"], values="gap")
    cols = [(f, m) for f in sorted(levels["family"].unique()) for m in models if (f, m) in w.columns]
    rows = [[int(ep), *(_num(w.loc[ep, c]) for c in cols)] for ep in sorted(w.index)]
    return tables.md(rows, ["Epoch", *(f"{f}, {m}" for f, m in cols)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("healthy", "control", "reference"):
        ap.add_argument(f"--{name}", required=True, metavar="NAME=FOLD_FOLDER")
    for part, text in (("total", "healthy against reference"), ("population", "healthy against control"),
                       ("amount", "control against reference")):
        ap.add_argument(f"--{part}", required=True, help=f"healthy_trained_tables.py --pool output: {text}")
    ap.add_argument("--cohort", default=hsr.COHORT)
    ap.add_argument("--targets", default="multitask_targets_v2.npz")
    ap.add_argument("--allow", nargs="*", default=["headache_disorders"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--first-epoch", type=int, default=9, help="levels.csv: epochs from this one on (9 = the joint epochs of P4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--markdown", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hsr.COHORT, hsr.TARGETS = args.cohort, args.targets
    runs = dict(a.split("=", 1) for a in (args.reference, args.control, args.healthy))      # P, R, H in this order
    models = tuple(runs)
    folders = {part: getattr(args, part) for part in PARTS}
    healthy_like = healthy_like_stems(os.path.join(args.cohort, args.targets), args.allow)
    text = []

    epochs = tables.epoch_table(runs)
    epochs.to_csv(os.path.join(args.out, "epochs.csv"), index=False)
    if len(epochs):
        text.append("## epochs\n\n" + md_epochs(epochs, models))
    levels = level_table(runs, args.first_epoch)
    levels.to_csv(os.path.join(args.out, "levels.csv"), index=False)
    if len(levels):
        text.append("## mean gap per epoch, validation fold\n\n" + md_levels(levels, models))

    frames = {split: three_frame(runs, split, healthy_like) for split in ("val", "test")}
    frames["pooled"] = pd.concat(list(frames.values()), ignore_index=True)
    for split in SETS:
        x = frames[split]
        mae, groups = join_mae(folders, models, split), join_groups(folders, models, split)
        status, contrasts = join_groups(folders, models, split, "report_status"), join_contrasts(folders, models, split)
        between, by_age = status_contrasts(x, models, args.n_boot), age_range_contrasts(x, models, args.n_boot)
        slopes, bands = tables.slope_table(x, models), band_table(x, models)
        for name, t in (("decomposition_mae", mae), ("decomposition_groups", groups),
                        ("decomposition_report_status", status), ("decomposition_contrasts", contrasts),
                        ("status_contrasts", between), ("age_contrasts", by_age), ("slopes", slopes), ("bands", bands)):
            t.to_csv(os.path.join(args.out, f"{name}_{split}.csv"), index=False)
        print(f"{split}: {len(x):,} adult recordings, {x['subject'].nunique():,} people")
        text.append(f"## {split}: {len(x):,} adult recordings, {x['subject'].nunique():,} people\n\n### mae\n\n{md_mae(mae, models)}")
        for family in sorted(groups["family"].dropna().unique()):
            text.append(f"### groups, {family}, {split}\n\n{md_groups(groups, models, family, tables.GROUPS)}")
            text.append(f"### target groups per age range, {family}, {split}\n\n"
                        f"{md_groups(groups, models, family, tables.AGE_GROUPS)}")
            text.append(f"### report status, {family}, {split}\n\n{md_groups(status, models, family)}")
        text.append(f"### contrasts, {split}\n\n{md_contrasts(contrasts, models)}")
        text.append(f"### report-status contrasts, {split}\n\n{md_status(between, models)}")
        text.append(f"### dementia and stroke by age range, {split}\n\n{md_status(by_age, models)}")
        text.append(f"### slopes, {split}\n\n{tables.md_slopes(slopes)}")
        text.append(f"### bands, {split}\n\n" + tables.md(
            [[r["family"], r["subset"], r["band"], f"{int(r['n']):,}", *(_num(r[f"gap_{m}"]) for m in models)]
             for _, r in bands.iterrows()], ["Source", "Subset", "Age band", "n", *(f"Gap {m}" for m in models)], left=3))
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write("\n\n".join(text) + "\n")
        print("wrote", args.markdown)


if __name__ == "__main__":
    main()

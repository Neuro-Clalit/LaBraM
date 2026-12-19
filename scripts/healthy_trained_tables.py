#!/usr/bin/env python
"""Tables of docs/healthy_trained_age.md, Section 7: a run trained on healthy-like recordings
only (``data.train_filter_targets``) against the same recipe trained on every recording.

It rebuilds the frames of ``scripts/healthy_trained_report.py`` from the two runs' saved
predictions (no GPU), writes that report's CSVs into ``--out`` and adds:

* ``epochs.csv``              validation / test / training-sample MAE per epoch of both runs
                              (from their ``log.txt``);
* ``contrasts_std_<split>.csv`` the matched contrasts (Eq. (2.4) of
                              docs/healthy_scale_followup.md) of both models in years and in
                              units of each model's healthy spread, and the paired difference of
                              the run to the reference in those units (Eq. (7.1) of the doc);
* ``contrasts_diff_<split>.csv`` the same contrasts of the paired difference of the two models'
                              predictions, in years (Eq. (7.2));
* ``slopes_<split>.csv``      slope of the gap on the age among the healthy reference recordings,
                              per source and model (Eq. (7.3));
* ``report_status_<split>.csv`` the gap against the healthy curve by report status and diagnosis,
                              both models and their paired difference.

``--pool`` adds the validation fold and the test split together as ``pooled`` (they share no
person, and neither model trained on either). ``--markdown FILE`` also writes the tables as
Markdown.

    python scripts/healthy_trained_tables.py --run P4FH_LN_L1=<fold folder> \\
        --reference P4F_LN_L1=<fold folder> --out docs/data/healthy_trained --markdown /tmp/tables.md
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import healthy_scale_report as hsr  # noqa: E402
import healthy_trained_report as ht  # noqa: E402
import status_counterfactual as sc  # noqa: E402
from labram.data.window_selection import healthy_like_stems  # noqa: E402
from labram.eval import healthy_scale as hs  # noqa: E402

GROUPS = ("reference", "unknown, health record", "unknown, no health record", "headache_disorders",
          "sleep_disorders", "epilepsy", "depression", "anxiety", "movement_and_cerebellar_disorders",
          "intracranial_and_spinal_tumors", "stroke", "dementia", "outside")
AGE_GROUPS = tuple(f"{g} {sc.band_label(lo, hi)}" for g in hsr.TARGET_GROUPS for lo, hi in hsr.AGE_SPLITS)
EPOCH_KEYS = ("train_mae", "train_eval_mae", "val_mae", "val_normal_mae", "val_abnormal_mae", "test_mae",
              "test_normal_mae", "test_abnormal_mae", "test_temple_mae", "test_lemon_mae")


def epoch_table(runs: dict) -> pd.DataFrame:
    rows = []
    for name, folder in runs.items():
        path = os.path.join(folder, "log.txt")
        if not os.path.exists(path):
            continue
        for line in open(path):
            d = json.loads(line)
            rows.append({"run": name, "epoch": d.get("epoch"), **{k: d.get(k, np.nan) for k in EPOCH_KEYS}})
    return pd.DataFrame(rows)


def slope_table(x: pd.DataFrame, models) -> pd.DataFrame:
    """Slope of the gap on the age (years per year) and spread of the gap among the healthy
    reference recordings of each source."""
    rows = []
    for family in sorted(x["family"].dropna().unique()):
        d = x[(x["family"] == family) & (x["ref"] == 1)]
        if len(d) < 30 or d["subject"].nunique() < 10:
            continue
        for m in models:
            gap = (d[m] - d["age"]).to_numpy()
            rows.append({"family": family, "model": m, "n": len(d), "slope": float(np.polyfit(d["age"].to_numpy(), gap, 1)[0]),
                         "gap": float(gap.mean()), "sd": float(gap.std()), "mae": float(np.abs(gap).mean())})
    return pd.DataFrame(rows)


def status_table(x: pd.DataFrame, run: str, ref: str, n_boot: int, min_n: int = 30) -> pd.DataFrame:
    """Gap against the healthy curve by report status (normal / abnormal / none) and diagnosis
    (none positive / any positive), for both models and for their paired difference."""
    status = x["true_status_abnormal"].to_numpy(float)
    any_dx = (x[hsr.diagnosis_columns(x)] == 1).any(axis=1).to_numpy()
    masks = {}
    for name, m in (("normal report", status == 0), ("abnormal report", status == 1), ("no report", np.isnan(status))):
        masks[f"{name}, no diagnosis"] = m & ~any_dx
        masks[f"{name}, a diagnosis"] = m & any_dx
    y = x.assign(_diff=x[run] - x[ref])
    parts = []
    for col, name in ((ref, ref), (run, run), ("_diff", f"{run} - {ref}")):
        t = hsr._drop_suppressed(hs.curve_adjusted_gap(y, col, masks, y["ref"] == 1, n_boot=n_boot,
                                                       subtract_age=col != "_diff"))
        t.insert(0, "model", name)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    return t[t["n"] >= min_n].reset_index(drop=True)


def extra_contrasts(x: pd.DataFrame, run: str, ref: str, n_boot: int):
    """(standardised contrasts of both models with the run's paired difference to the reference,
    contrasts of the paired prediction difference in years)."""
    y = x.rename(columns={ref: "plain"})
    groups = hsr.group_table(y, ["plain", run], n_boot)
    std = hsr.standardised_contrasts(y, ["plain", run], groups, n_boot, hsr.PAIRS)
    std["model"] = std["model"].replace({"plain": ref})
    diff = hsr.contrast_table(x.assign(_diff=x[run] - x[ref]), ["_diff"], n_boot, hsr.PAIRS, subtract_age=False)
    diff["model"] = f"{run} - {ref}"
    return std, diff


# ------------------------------------------------------------------ markdown
def ci(v, lo, hi, digits=2):
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def md(rows, header, left=1):
    """A Markdown table; the first ``left`` columns hold text (left-aligned), the others numbers."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i < left else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def md_epochs(e: pd.DataFrame, run: str, ref: str) -> str:
    w = e.pivot_table(index="epoch", columns="run", values=["val_mae", "test_mae", "train_eval_mae"])
    rows = []
    for ep in sorted(w.index):
        def v(k, r):
            x = w.get((k, r), pd.Series(dtype=float)).get(ep, np.nan)
            return f"{x:.2f}" if np.isfinite(x) else "–"
        rows.append([int(ep), v("val_mae", ref), v("val_mae", run), v("test_mae", ref), v("test_mae", run),
                     v("train_eval_mae", ref), v("train_eval_mae", run)])
    return md(rows, ["Epoch", f"val, {ref}", f"val, {run}", f"test, {ref}", f"test, {run}", f"train sample, {ref}",
                     f"train sample, {run}"])


def md_mae(mae: pd.DataFrame, run: str, ref: str) -> str:
    rows = []
    for _, r in mae.iterrows():
        rows.append([r["family"], r["subset"].strip() if not r["subset"].startswith("  ") else "– " + r["subset"].strip(),
                     f"{int(r['n']):,}", f"{r['age']:.1f}", f"{r[f'mae_{ref}']:.2f}", f"{r[f'mae_{run}']:.2f}",
                     ci(r["mae_diff"], r["mae_diff_lo"], r["mae_diff_hi"]), f"{r[f'gap_{ref}']:+.2f}", f"{r[f'gap_{run}']:+.2f}"])
    return md(rows, ["Source", "Subset", "n", "Age", f"MAE {ref}", f"MAE {run}", "MAE difference", f"Gap {ref}", f"Gap {run}"], left=2)


def md_groups(g: pd.DataFrame, run: str, ref: str, family: str, names) -> str:
    g = g[g["family"] == family].set_index(["model", "group"])
    rows = []
    for name in names:
        if (ref, name) not in g.index or (run, name) not in g.index:
            continue
        a, b = g.loc[(ref, name)], g.loc[(run, name)]
        d = g.loc[(f"{run} - {ref}", name)] if (f"{run} - {ref}", name) in g.index else None
        rows.append([name.replace("_", " "), f"{int(a['n']):,}", f"{a['age']:.1f}", f"{a['gap']:+.2f}", f"{b['gap']:+.2f}",
                     ci(a["adj"], a["adj_lo"], a["adj_hi"]), ci(b["adj"], b["adj_lo"], b["adj_hi"]),
                     f"{a['d']:+.2f}", f"{b['d']:+.2f}", ci(d["adj"], d["adj_lo"], d["adj_hi"]) if d is not None else "–"])
    return md(rows, ["Group", "n", "Age", f"Gap {ref}", f"Gap {run}", f"Adjusted {ref}", f"Adjusted {run}",
                     f"d {ref}", f"d {run}", "Paired difference"])


def md_contrasts(std: pd.DataFrame, diff: pd.DataFrame, run: str, ref: str) -> str:
    keys = ["target", "contrast", "family"]
    a, b = (std[std["model"] == m].set_index(keys) for m in (ref, run))
    d = diff.set_index(keys)
    rows = []
    for k in a.index:
        if k not in b.index:
            continue
        ra, rb = a.loc[k], b.loc[k]
        rd = d.loc[k] if k in d.index else None
        rows.append([k[2], k[0], k[1], f"{int(ra['n_target']):,}", ci(ra["diff"], ra["diff_lo"], ra["diff_hi"]),
                     ci(rb["diff"], rb["diff_lo"], rb["diff_hi"]),
                     ci(rd["diff"], rd["diff_lo"], rd["diff_hi"]) if rd is not None else "–",
                     f"{ra['std']:+.2f}", f"{rb['std']:+.2f}",
                     ci(rb["std_vs_plain"], rb["std_vs_plain_lo"], rb["std_vs_plain_hi"])])
    return md(rows, ["Source", "Target", "Against", "n target", f"Years, {ref}", f"Years, {run}", "Years, paired",
                     f"σ units, {ref}", f"σ units, {run}", "σ units, paired"], left=3)


def md_bands(b: pd.DataFrame, run: str, ref: str) -> str:
    rows = [[r["family"], r["subset"], r["band"], f"{int(r['n']):,}", f"{r[f'gap_{ref}']:+.2f}", f"{r[f'gap_{run}']:+.2f}",
             f"{r[f'gap_{run}'] - r[f'gap_{ref}']:+.2f}"] for _, r in b.iterrows()]
    return md(rows, ["Source", "Subset", "Age band", "n", f"Gap {ref}", f"Gap {run}", "Difference"], left=3)


def md_slopes(s: pd.DataFrame) -> str:
    rows = [[r["family"], r["model"], f"{int(r['n']):,}", f"{r['slope']:+.3f}", f"{r['gap']:+.2f}", f"{r['sd']:.2f}",
             f"{r['mae']:.2f}"] for _, r in s.iterrows()]
    return md(rows, ["Source", "Model", "n", "Slope", "Mean gap", "Spread", "MAE"], left=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, metavar="NAME=FOLD_FOLDER")
    ap.add_argument("--reference", required=True, metavar="NAME=FOLD_FOLDER")
    ap.add_argument("--cohort", default=hsr.COHORT)
    ap.add_argument("--targets", default="multitask_targets_v2.npz")
    ap.add_argument("--allow", nargs="*", default=["headache_disorders"])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--select", choices=["healthy", "all"], default="healthy")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", action="store_true",
                    help="also the splits together (`pooled`): they share no person and neither model trained on them")
    ap.add_argument("--markdown", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hsr.COHORT, hsr.TARGETS = args.cohort, args.targets
    (run, run_dir), (ref, ref_dir) = args.run.split("=", 1), args.reference.split("=", 1)
    healthy_like = healthy_like_stems(os.path.join(args.cohort, args.targets), args.allow)
    text = []
    epochs = epoch_table({ref: ref_dir, run: run_dir})
    epochs.to_csv(os.path.join(args.out, "epochs.csv"), index=False)
    if len(epochs):
        text.append("## epochs\n\n" + md_epochs(epochs, run, ref))
    frames = {split: ht.split_frame({ref: ref_dir, run: run_dir}, split, healthy_like, args.select == "healthy")
              for split in args.splits}
    if args.pool and len(frames) > 1:                         # every held-out recording, one healthy curve per source
        epochs_used = next(iter(frames.values())).attrs["epochs"]
        frames["pooled"] = pd.concat(list(frames.values()), ignore_index=True)
        frames["pooled"].attrs["epochs"] = epochs_used
    for split, x in frames.items():
        head = (f"{split}: {len(x):,} adult recordings, {x['subject'].nunique():,} people, "
                f"{int(x['healthy_like'].sum()):,} healthy-like; epochs {x.attrs['epochs']}")
        print(head)
        mae = ht.mae_table(x, run, ref, args.allow, args.n_boot)
        groups = ht.group_tables(x, run, ref, args.n_boot)
        bands = ht.band_table(x, run, ref)
        slopes = slope_table(x, [ref, run])
        std, diff = extra_contrasts(x, run, ref, args.n_boot)
        status = status_table(x, run, ref, args.n_boot)
        for name, t in (("mae", mae), ("groups", groups), ("bands", bands), ("slopes", slopes),
                        ("contrasts_std", std), ("contrasts_diff", diff), ("report_status", status)):
            t.to_csv(os.path.join(args.out, f"{name}_{split}.csv"), index=False)
        text.append(f"## {head}\n\n### mae\n\n{md_mae(mae, run, ref)}")
        if len(groups):
            for family in sorted(groups["family"].dropna().unique()):
                text.append(f"### groups, {family}, {split}\n\n{md_groups(groups, run, ref, family, GROUPS)}")
                text.append(f"### target groups per age range, {family}, {split}\n\n"
                            f"{md_groups(groups, run, ref, family, AGE_GROUPS)}")
        if len(status):
            names = list(dict.fromkeys(status["group"]))
            for family in sorted(status["family"].dropna().unique()):
                text.append(f"### report status, {family}, {split}\n\n{md_groups(status, run, ref, family, names)}")
        if len(std):
            text.append(f"### contrasts, {split}\n\n{md_contrasts(std, diff, run, ref)}")
        text.append(f"### bands, {split}\n\n{md_bands(bands, run, ref)}")
        text.append(f"### slopes, {split}\n\n{md_slopes(slopes)}")
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write("\n\n".join(text) + "\n")
        print("wrote", args.markdown)


if __name__ == "__main__":
    main()

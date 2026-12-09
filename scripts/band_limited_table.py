#!/usr/bin/env python
"""Band-limited and device-robust window models against the same model on the raw input, per report cohort
(technical report, Section 6.4, Table 37 and Figure 25; ``scripts/external_runs/band_limited_models.sh``).

For every set (``NAME:COHORT:EVAL.json[,EVAL.json...][:FAMILY]``, as in ``report_model_table.py``) the
models are scored on the same units: adults, recordings, or sessions (mean of their files) where the
cohort has several files per session (TDBRAIN, Dortmund). Per subset (all; healthy = normal report or
healthy volunteer; pathological = abnormal report or patient) and model:

* MAE in years with a 95 % interval from 2,000 resamples of people;
* bias (mean of prediction minus age), r and R^2;
* the paired change of the MAE against ``--reference`` (same units, same resampled people), with its
  95 % interval: negative = the model is better than the reference.

Small cells are left out: a subset needs 30 units and 10 people, 10 units for the open cohorts
(LEMON, Dortmund, CHBP). Writes ``metrics.csv`` (long), ``table.md`` (the report's table) and, with
``--figure``, the paired changes as a dot-and-interval plot (one row per cohort and subset).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from external_cohort_table import load_meta  # noqa: E402

OPEN = {"lemon", "dortmund", "chbp"}          # per-recording points may be shown; smaller cells allowed
NAMES = {"temple": "Temple", "harvard": "Harvard", "tdbrain": "TDBRAIN", "lemon": "LEMON",
         "dortmund": "Dortmund", "srm": "SRM", "chbp": "CHBP"}
GROUP_NAMES = {"temple": ("normal report", "abnormal report"), "harvard": ("normal report", "abnormal report"),
               "tdbrain": ("healthy", "patients")}


def unit_frame(meta, preds):
    """One row per scoring unit with every model's prediction; units scored by all models only."""
    cols = ["subject", "age", "healthy", "pathological"] + (["session", "task"] if "task" in meta else [])
    d = meta[cols].join(pd.DataFrame(preds), how="inner").dropna(subset=list(preds))
    if "task" in meta:
        agg = {"age": "first", "healthy": "first", "pathological": "first", **{m: "mean" for m in preds}}
        d = d.groupby(["subject", "session"]).agg(agg).reset_index()
    return d.reset_index(drop=True)


def boot_weights(subjects, n_boot=2000, seed=0):
    """(n_boot, people) resampling counts of the people, and each unit's person index."""
    uniq, inv = np.unique(np.asarray(subjects), return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)])
    return w, inv, len(uniq)


def score(d, models, reference, n_boot=2000, seed=0):
    """Metrics of every model on the units ``d`` and the paired MAE change against ``reference``."""
    w, inv, people = boot_weights(d["subject"], n_boot, seed)
    y = d["age"].to_numpy(float)
    count = np.bincount(inv, minlength=people)
    sst = ((y - y.mean()) ** 2).sum()
    abs_err, boot = {}, {}
    for m in models:
        e = d[m].to_numpy(float) - y
        abs_err[m] = np.abs(e)
        boot[m] = (w @ np.bincount(inv, np.abs(e), minlength=people)) / (w @ count)
    rows = []
    for m in models:
        e = d[m].to_numpy(float) - y
        delta = boot[m] - boot[reference]
        rows.append({"model": m, "n": len(d), "people": people, "age_mean": y.mean(),
                     "mae": abs_err[m].mean(), "mae_lo": np.percentile(boot[m], 2.5),
                     "mae_hi": np.percentile(boot[m], 97.5), "bias": e.mean(),
                     "r": np.corrcoef(d[m].to_numpy(float), y)[0, 1], "r2": 1 - (e ** 2).sum() / sst,
                     "delta": abs_err[m].mean() - abs_err[reference].mean(),
                     "delta_lo": np.percentile(delta, 2.5), "delta_hi": np.percentile(delta, 97.5)})
    return rows


def subsets(name, d):
    out = [("all", d)]
    if d.healthy.any() and d.pathological.any():
        out += [("healthy", d[d.healthy]), ("pathological", d[d.pathological])]
    return out


def big_enough(name, g):
    return len(g) >= (10 if name in OPEN else 30) and g["subject"].nunique() >= (1 if name in OPEN else 10)


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def markdown(df, models, reference, labels):
    head = ["cohort and subset", "n"] + [labels.get(m, m) for m in models]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (cohort, subset), g in df.groupby(["cohort", "subset"], sort=False):
        g = g.set_index("model")
        cells = [row_label(cohort, subset), f"{int(g.loc[reference, 'n']):,}"]
        best = g["mae"].min()
        for m in models:
            r = g.loc[m]
            mae = f"{r.mae:.2f}"
            mae = f"**{mae}**" if round(r.mae, 2) <= round(best, 2) + 0.15 else mae
            r2 = f"{r.r2:.2f}".replace("-", "−")
            if m == reference:
                cells.append(f"{mae} ({r2})")
            else:
                cells.append(f"{mae} ({r2}), {signed(r.delta)} [{signed(r.delta_lo)}, {signed(r.delta_hi)}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
# validated with the dataviz skill's validate_palette.js (all pairs, light surface): CVD dE >= 11.8,
# normal-vision dE >= 23.8; two sit below 3:1 contrast, so every point carries its value as a label
PALETTE = ["#6a4ce2", "#f2a600", "#00b894"]


def row_label(cohort, subset):
    label = NAMES.get(cohort, cohort)
    if subset != "all":
        label += ", " + GROUP_NAMES.get(cohort, ("healthy", "pathological"))[subset == "pathological"]
    return label


def figure(df, models, reference, labels, path):
    """Paired MAE change against ``reference`` per cohort and subset, one colour per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    others = [m for m in models if m != reference]
    rows = list(dict.fromkeys(zip(df.cohort, df.subset)))
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 1.6))
    step = 0.24
    for j, m in enumerate(others):
        g = df[df.model == m].set_index(["cohort", "subset"])
        for i, key in enumerate(rows):
            r = g.loc[key]
            y = i + (j - (len(others) - 1) / 2) * step
            ax.plot([r.delta_lo, r.delta_hi], [y, y], color=PALETTE[j], lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([r.delta], [y], s=46, color=PALETTE[j], edgecolor="white", linewidth=1.5, zorder=3,
                       label=labels.get(m, m) if i == 0 else None)
            ax.text(r.delta_hi + 0.08, y, signed(r.delta), va="center", ha="left", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    ax.set_yticks(range(len(rows)), [row_label(*k) for k in rows], fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(f"change of the MAE against {labels.get(reference, reference)} (years); negative = better",
                  fontsize=10, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    lo, hi = df.loc[df.model != reference, "delta_lo"].min(), df.loc[df.model != reference, "delta_hi"].max()
    ax.set_xlim(lo - 0.3, hi + 0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 0.3 / len(rows)), ncol=len(others), frameon=False,
              fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", action="append", required=True, metavar="NAME:COHORT:EVAL.json[,EVAL.json...][:FAMILY]")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--label", action="append", default=[], metavar="MODEL=TEXT", help="column title of a model")
    ap.add_argument("--min-age", type=float, default=18.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--figure", default=None, help="PNG of the paired changes against --reference")
    args = ap.parse_args()
    labels = dict(s.split("=", 1) for s in args.label)
    rows = []
    for spec in args.set:
        name, cdir, evs, *family = spec.split(":")
        meta = load_meta(cdir, family[0] if family else None, args.min_age)
        res = {}
        for ev in evs.split(","):
            res.update(json.load(open(ev)))
        missing = [m for m in args.models if m not in res]
        if missing:
            raise SystemExit(f"{name}: not scored by {missing}")
        preds = {m: pd.Series(res[m]["splits"]["test"]["predictions"], dtype=float) for m in args.models}
        d = unit_frame(meta, preds)
        for subset, g in subsets(name, d):
            if big_enough(name, g):
                rows += [{"cohort": name, "subset": subset, **r} for r in score(g, args.models, args.reference)]
        print(f"{name}: {len(d)} units", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    with open(os.path.join(args.out_dir, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown(df, args.models, args.reference, labels))
    if args.figure:
        figure(df, args.models, args.reference, labels, args.figure)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(df.pivot_table(index=["cohort", "subset"], columns="model", values="mae", sort=False).round(2).to_string())
        print(df.pivot_table(index=["cohort", "subset"], columns="model", values="delta", sort=False).round(2).to_string())


if __name__ == "__main__":
    main()

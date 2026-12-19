#!/usr/bin/env python
"""Configuration ablations of the report's model P4F_LN_L1 on fold 0 (technical report, Section 5.4).

Every run is one fold-0 model trained with the P4F_LN_L1 configuration and one change (submit_grid.sh,
run_local_p4f_ablation.sh), scored on the report cohorts by ``scripts/mil_runs/eval_p4_features.sh``
(Temple and Harvard test split: first 5 minutes after the 60 s trims; TDBRAIN, LEMON, Dortmund, SRM: every
window). Units as in the report's Table 3: adults, TDBRAIN and Dortmund as sessions (mean of a session's
files). Writes to ``--out``:

* ``runs.csv``     -- per run: best validation epoch and MAE (log.txt), MAE per set, and the paired change
                      against ``--ref`` with a 95 % interval from resampling people (2,000 draws);
* ``curves.csv``   -- validation, test and train-eval MAE per epoch (log.txt);
* ``attention.csv``-- attention statistics on the Temple + Harvard test windows (Eqs. in the report):
                      effective number of windows n_eff = 1 / sum_i alpha_i^2 as a share of the n windows,
                      largest relative weight n max_i alpha_i, median over recordings of the Spearman
                      correlation between a window's weight and its absolute error, and the MAE of the
                      attention-pooled prediction against the plain mean of the window predictions;
* ``fig_p4f_ablation_curves.png`` (``--figure``): validation and test MAE per epoch.

Aggregates only (no per-recording rows), so the outputs can live in git.

    PYTHONPATH=. python scripts/p4f_ablation_report.py --ref P4F_LN \\
        --run P4F_LN=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 ... \\
        --out docs/data/external_eval/tech_report/p4f_ablation --figure docs/tech_report/fig_p4f_ablation_curves.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from external_cohort_table import load_meta  # noqa: E402

E = "/data/datasets/EEG-public"
OWN = "/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1"
EXT = {"tdbrain": ("TDBRAIN", f"{E}/TDBRAIN/cohorts/tdbrain_v1"), "lemon": ("LEMON", f"{E}/LEMON/cohorts/lemon_v1"),
       "dortmund": ("Dortmund", f"{E}/DORTMUND/cohorts/dortmund_v1"), "srm": ("SRM", f"{E}/SRM/cohorts/srm_v1")}


def paired(err_a, err_b, people, n=2000, seed=0):
    """MAE(a) - MAE(b) on the same units and its 95 % interval from resampling people."""
    d = np.abs(err_a) - np.abs(err_b)
    idx = pd.factorize(people)[0]
    s, c = np.bincount(idx, weights=d), np.bincount(idx).astype(float)
    draw = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    m = s[draw].sum(1) / c[draw].sum(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run_dir(path):
    """A run folder with eval/ and log.txt (a CV fold job keeps them under cv/fold_0)."""
    sub = os.path.join(path, "cv", "fold_0")
    return sub if os.path.isdir(os.path.join(sub, "eval")) else path


def predictions(path, key):
    d = json.load(open(os.path.join(run_dir(path), "eval", f"{key}.json")))
    return pd.Series(d[next(iter(d))]["splits"]["test"]["predictions"], dtype=float)


def sets(runs):
    """[(set name, frame with age, person and one column per run)] in the order of the report's Table 4."""
    own = pd.DataFrame({r: predictions(p, "own") for r, p in runs.items()})
    out = []
    parts = []
    for fam, name in (("temple", "Temple"), ("harvard", "Harvard")):
        m = load_meta(OWN, fam)
        x = m[["subject", "age", "label"]].join(own, how="inner").dropna(subset=["age", *runs])
        x["label"] = x["label"].where(x["label"].isin(["normal", "abnormal"]), "unlabelled")
        x["person"] = fam + ":" + x["subject"].astype(str)
        parts.append(x)
        out.append((f"{name}, all", x))
        for lab, ln in (("normal", "normal report"), ("abnormal", "abnormal report"), ("unlabelled", "no report")):
            if (x.label == lab).sum() >= 30:
                out.append((f"{name}, {ln}", x[x.label == lab]))
    out.append(("Temple + Harvard", pd.concat(parts)))
    ext = []
    for key, (name, cdir) in EXT.items():
        m = load_meta(cdir)
        pred = pd.DataFrame({r: predictions(p, key) for r, p in runs.items()})
        cols = ["subject", "age", "healthy"] + (["session"] if "task" in m else [])
        x = m[cols].join(pred, how="inner").dropna(subset=list(runs))
        if "session" in cols:                                   # TDBRAIN, Dortmund: one unit per session
            x = x.groupby(["subject", "session"]).agg({"age": "first", "healthy": "first",
                                                       **{r: "mean" for r in runs}}).reset_index()
        x["person"] = key + ":" + x["subject"].astype(str)
        out.append((name, x))
        if key == "tdbrain":
            h = x.healthy.astype(bool)
            out += [("TDBRAIN, healthy controls", x[h]), ("TDBRAIN, patients", x[~h])]
        ext.append(x)
    out.append(("TDBRAIN, LEMON, Dortmund, SRM", pd.concat(ext)))
    return out


def log_curves(path):
    rows = [json.loads(line) for line in open(os.path.join(run_dir(path), "log.txt")) if line.startswith("{")]
    return pd.DataFrame([{"epoch": r["epoch"], "val": r.get("val_mae"), "test": r.get("test_mae"),
                          "train_eval": r.get("train_eval_mae")} for r in rows if "epoch" in r])


def attention_stats(path, name, min_windows=8):
    w = pd.read_parquet(os.path.join(run_dir(path), "eval", "windows", "own", f"{name}_test.parquet"),
                        columns=["recording", "alpha", "window_pred", "age"])
    rows = []
    for rec, g in w.groupby("recording", sort=False):
        n = len(g)
        if n < min_windows:
            continue
        a = g["alpha"].to_numpy() / g["alpha"].sum()
        p, y = g["window_pred"].to_numpy(), g["age"].iloc[0]
        err = np.abs(p - y)
        rho = spearmanr(a, err)[0] if np.ptp(a) > 0 and np.ptp(err) > 0 else np.nan
        rows.append({"n": n, "share": 1 / (a ** 2).sum() / n, "max_rel": n * a.max(), "rho": rho,
                     "err_att": abs((a * p).sum() - y), "err_mean": abs(p.mean() - y), "sd": p.std(ddof=1)})
    r = pd.DataFrame(rows)
    return {"recordings": len(r), "windows_median": r.n.median(), "neff_share": r.share.mean(),
            "max_rel_weight": r.max_rel.mean(), "rho_median": r.rho.median(), "rho_negative_share": (r.rho < 0).mean(),
            "mae_attention": r.err_att.mean(), "mae_plain_mean": r.err_mean.mean(), "window_sd": r.sd.mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    ap.add_argument("--ref", required=True, help="the run the others are compared with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", default=None)
    ap.add_argument("--curves", nargs="*", default=None, help="runs drawn in the figure (default: all)")
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.run)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for name, x in sets(runs):
        row = {"set": name, "units": len(x), "people": x.person.nunique()}
        for r in runs:
            row[r] = (x[r] - x.age).abs().mean()
            if r != args.ref:
                row[f"Δ {r}"], row[f"Δ {r} lo"], row[f"Δ {r} hi"] = paired(
                    (x[r] - x.age).to_numpy(), (x[args.ref] - x.age).to_numpy(), x.person.to_numpy())
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "sets.csv"), index=False)
    curves, info, att = [], [], []
    for r, p in runs.items():
        c = log_curves(p).assign(run=r)
        curves.append(c)
        best = c.loc[c.val.idxmin()]
        info.append({"run": r, "best_epoch": int(best.epoch), "val_best": best.val, "test_at_best": best.test,
                     "train_eval_last": c.train_eval.dropna().iloc[-1] if c.train_eval.notna().any() else np.nan})
        name = next(f[:-len("_test.parquet")] for f in sorted(os.listdir(os.path.join(run_dir(p), "eval", "windows", "own")))
                    if f.endswith("_test.parquet"))
        att.append({"run": r, **attention_stats(p, name)})
    pd.concat(curves).to_csv(os.path.join(args.out, "curves.csv"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(args.out, "runs.csv"), index=False)
    pd.DataFrame(att).to_csv(os.path.join(args.out, "attention.csv"), index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(pd.DataFrame(info).round(2).to_string(index=False))
    print(pd.DataFrame(att).round(3).to_string(index=False))
    if args.figure:
        figure(pd.concat(curves), args.curves or list(runs), args.figure)


def figure(c, show, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#00b894", "#257de0", "#6a4ce2", "#f47230", "#ec4647", "#4d4d4d", "#b8860b"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split, title in ((axes[0], "val", "(a) validation fold"), (axes[1], "test", "(b) held-out test split")):
        for span, color in (((-0.5, 7.5), "#e8f0fb"), ((7.5, 8.5), "#fdf3d8"), ((8.5, 16.5), "#efe8f8")):
            ax.axvspan(*span, color=color, lw=0, zorder=0)
        for k, r in enumerate(show):
            d = c[(c.run == r) & c[split].notna()]
            ax.plot(d.epoch, d[split], marker="o", ms=3.5, lw=1.8, color=colors[k % len(colors)], label=r)
        ax.set_title(title)
        ax.set_xlabel("epoch (window | attention only | joint)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recording MAE (years)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()

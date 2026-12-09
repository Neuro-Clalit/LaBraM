#!/usr/bin/env python
"""Result figures of the technical report for its final models (``docs/tech_report/``).

Drawn from the tables that ``scripts/tech_report_fm_tables.py`` writes (aggregates only):

* ``fig_final_mae.png`` (Section 2.3, Figure 4): MAE per cohort of the window model E2L, the P4, P4F and
  REVE ensembles and the P4F + REVE ensemble, with 95 % intervals over people, next to the best
  published MAE (hatched).
* ``fig_final_pred_vs_age.png`` (Section 2.3, Figure 5): mean predicted age per age bin and cohort for the
  four ensembles (``binned.csv``; a bin needs 30 units of 10 people, 10 units in the open cohorts).
* ``fig_sota.png`` (Section 2.2, Figure 3): the P4F + REVE ensemble against every published result on the
  same cohorts (``PUBLISHED`` of the table script), MAE and R^2.

    python scripts/tech_report_final_figures.py --tables docs/data/external_eval/tech_report/fm_encoders \\
        --model-table docs/data/external_eval/tech_report/model_table.csv --out-dir docs/tech_report
"""
import argparse
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tech_report_fm_tables as tr  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402
from labram.eval.age_plots import assert_max_columns, panel_labels  # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
COLORS = {"E2L": "#a6a59f", fc.P4ENS: "#9cc3ee", fc.P4FENS: "#2a78d6", fc.REVEENS: "#1baf7a", fc.BOTHF: "#eb6834"}
LABELS = {"E2L": "E2L (window model)", fc.P4ENS: "P4 ensemble", fc.P4FENS: "P4F ensemble (P4 + window features)",
          fc.REVEENS: "REVE ensemble", fc.BOTHF: "P4F + REVE ensemble (best)"}
# cohort key of model_table.csv / binned.csv, row of main.csv, display name, setting, unit
COHORTS = [("temple", "Temple, all", "Temple (TUH)", "in-domain", "rec."),
           ("harvard", "Harvard, all", "Harvard (HEEDB)", "in-domain", "rec."),
           ("tdbrain", "TDBRAIN", "TDBRAIN", "zero-shot", "sessions"), ("lemon", "LEMON", "LEMON", "zero-shot", "rec."),
           ("dortmund", "Dortmund", "Dortmund", "zero-shot", "sessions"), ("srm", "SRM", "SRM", "zero-shot", "rec."),
           ("chbp", "CHBP", "CHBP", "zero-shot", "rec.")]
# best published MAE per whole cohort, as in the earlier version of the figure: (kind, MAE). Temple: Gemein et
# al. report 6.60 (normal) and 12.85 (abnormal) on the TUAB evaluation set, 9.45 weighted by its 150 / 126 recordings
COHORT_PUBLISHED = {"temple": [("within", 9.45)], "tdbrain": [("within", 5.96), ("zero-shot", 8.36)],
                    "lemon": [("within", 7.75), ("zero-shot", 9.91)], "dortmund": [("zero-shot", 7.69)],
                    "chbp": [("within", 6.48)]}
PUBLISHED_STYLE = {"within": ("published, trained on the cohort", "#eda100", "s"),
                   "zero-shot": ("published, zero-shot", "#e87ba4", "^"),
                   "unclear": ("published, protocol not stated", "#8e7cc3", "D"),
                   "abstract": ("published, conference abstract only", "#ffffff", "o")}


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def mae_bars(path, main, e2l, top=11.0):
    """MAE per cohort: five of our models and the best published values."""
    models = ["E2L", fc.P4ENS, fc.P4FENS, fc.REVEENS, fc.BOTHF]
    fig, ax = plt.subplots(figsize=(14, 6.2))
    width = 0.118
    x = np.arange(len(COHORTS))
    for j, m in enumerate(models):
        if m == "E2L":
            rows = [e2l.loc[c] for c, *_ in COHORTS]
            mae, lo, hi = (np.array([r[k] for r in rows]) for k in ("mae", "mae_lo", "mae_hi"))
        else:
            mae, lo, hi = (np.array([main.loc[r, f"MAE {m}{s}"] for _, r, *_ in COHORTS]) for s in ("", " lo", " hi"))
        xs = x + (j - 3) * width
        ax.bar(xs, mae, width - 0.02, color=COLORS[m], label=LABELS[m], zorder=2)
        ax.errorbar(xs, mae, yerr=[mae - lo, hi - mae], fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
        for xi, v in zip(xs, mae):
            ax.text(xi, 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90, zorder=4,
                    color="white" if m in (fc.P4FENS, fc.BOTHF, fc.REVEENS) else INK, fontweight="bold")
    for j, kind in enumerate(("within", "zero-shot")):
        label, color, _ = PUBLISHED_STYLE[kind]
        pts = [(i, v) for i, (c, *_) in enumerate(COHORTS) for k, v in COHORT_PUBLISHED.get(c, []) if k == kind]
        xs = np.array([i for i, _ in pts]) + (j + 2) * width
        ax.bar(xs, [v for _, v in pts], width - 0.02, color=color, hatch="///", edgecolor="white", linewidth=0,
               label=label, zorder=2)
        for xi, (_, v) in zip(xs, pts):
            ax.text(xi, 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90, color=INK,
                    fontweight="bold", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
    ticks = []
    for i, (c, r, name, setting, unit) in enumerate(COHORTS):
        base = main.loc[r, "mae_predict_mean"]
        if base < top:
            ax.hlines(base, i - 3.5 * width, i + 3.5 * width, colors=MUTED, linestyles="--", lw=1.4, zorder=5)
        ticks.append(f"{name}\n{setting}, n = {int(main.loc[r, 'n']):,} {unit}\nmean age {main.loc[r, 'age_mean']:.0f} y\n"
                     f"predicting the mean: {base:.1f} y")
    ax.set_xticks(x, ticks, fontsize=8.6, color=INK)
    ax.set_ylim(0, top)
    ax.set_ylabel("MAE (years), adults", color=INK)
    clean(ax)
    ax.legend(frameon=False, fontsize=8.6, loc="upper left", ncol=2)
    fig.tight_layout()
    assert_max_columns(fig)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def with_gaps(v):
    """The bins of one model in age order, with an empty row wherever a bin is missing (too few
    recordings), so that a line or band is not drawn across the gap."""
    v = v.sort_values("bin").set_index("bin")
    width = float(v["width"].iloc[0])
    return v.reindex(np.arange(v.index.min(), v.index.max() + width / 2, width))


def pred_vs_age(path, binned):
    """Mean prediction per age bin of each cohort for the four ensembles; band: +- 1 SD of the best."""
    models = [fc.P4ENS, fc.P4FENS, fc.REVEENS, fc.BOTHF]
    fig = plt.figure(figsize=(14, 19))
    gs = fig.add_gridspec(4, 2)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(len(COHORTS))]
    for ax, (c, _, name, setting, unit) in zip(axes, COHORTS):
        d = binned[binned.cohort == c]
        best = with_gaps(d[d.model == fc.BOTHF])
        ax.fill_between(best.age, best.pred - best.sd, best.pred + best.sd, color=COLORS[fc.BOTHF], alpha=0.16, lw=0)
        lim = (15, 92) if c in ("temple", "harvard", "tdbrain") else (15, 80)
        ax.plot(lim, lim, color=MUTED, ls=":", lw=1.2)
        for m in models:
            v = with_gaps(d[d.model == m])
            ax.plot(v.age, v.pred, color=COLORS[m], marker="o", ms=4 if m != fc.BOTHF else 5.5,
                    lw=1.3 if m != fc.BOTHF else 2.2, zorder=3 if m != fc.BOTHF else 4)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("true age (years)")
        ax.set_ylabel("predicted age (years)")
        width = int(best["width"].dropna().iloc[0])
        ax.set_title(f"{name}, {setting} ({width}-year bins)")
        clean(ax)
    legend = fig.add_subplot(gs[3, 1])
    legend.axis("off")
    handles = [plt.Line2D([], [], color=COLORS[m], marker="o", lw=2.2 if m == fc.BOTHF else 1.3, label=LABELS[m])
               for m in models]
    handles += [plt.Rectangle((0, 0), 1, 1, color=COLORS[fc.BOTHF], alpha=0.16, label="± 1 SD of the P4F + REVE ensemble"),
                plt.Line2D([], [], color=MUTED, ls=":", lw=1.2, label="identity")]
    legend.legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.tight_layout()
    panel_labels(axes)
    assert_max_columns(fig)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def sota(path, main):
    """The best model against every published result of the same cohort: (a) MAE, (b) R^2."""
    rows = [r for r in tr.SOTA_ROWS]
    y = {r: i for i, (r, _, _) in enumerate(rows)}
    fig, axes = plt.subplots(2, 1, figsize=(14, 12.5))
    for ax, (col, label) in zip(axes, (("MAE", "MAE (years); lower is better"), ("R2", "$R^2$; higher is better"))):
        for r, name, setting in rows:
            v = main.loc[r, f"{col} {fc.BOTHF}"]
            if col == "MAE":
                lo, hi = main.loc[r, f"MAE {fc.BOTHF} lo"], main.loc[r, f"MAE {fc.BOTHF} hi"]
                ax.errorbar([v], [y[r]], xerr=[[v - lo], [hi - v]], fmt="none", ecolor=COLORS[fc.BOTHF], elinewidth=2.2,
                            capsize=4, zorder=3)
            ax.scatter([v], [y[r]], s=120, color=COLORS[fc.BOTHF], edgecolor=INK, linewidth=0.8, zorder=4)
            ax.text(v, y[r] - 0.27, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, color=COLORS[fc.BOTHF],
                    fontweight="bold")
        points = sorted((r, mae if col == "MAE" else r2, study, key, kind)
                        for r, study, key, _, mae, kind, r2 in tr.PUBLISHED if (mae if col == "MAE" else r2) is not None)
        near = 1.5 if col == "MAE" else 0.16           # labels closer than this share no line
        last = {}                                      # row -> (value, line) of the label before
        for r, v, study, key, kind in points:
            _, color, marker = PUBLISHED_STYLE[kind]
            ax.scatter([v], [y[r]], s=85, marker=marker, color=color, edgecolor=INK, linewidth=0.9, zorder=3)
            line = 1 - last[r][1] if r in last and v - last[r][0] < near else 0
            last[r] = (v, line)
            year = re.search(r"\d{4}", key).group(0)
            ax.text(v, y[r] + 0.17 + 0.17 * line, f"{study.split()[0]} {year}: {v:.2f}", ha="center", va="top",
                    fontsize=8.5, color=INK)
        ax.set_yticks(range(len(rows)), [f"{name}\n(ours: {setting})" for _, name, setting in rows], fontsize=10, color=INK)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_xlabel(label, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        for i in range(len(rows)):
            ax.axhline(i + 0.5, color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.set_title("Mean absolute error" if col == "MAE" else "Coefficient of determination")
    handles = [plt.Line2D([], [], color=COLORS[fc.BOTHF], marker="o", ms=10, mec=INK, lw=2.2,
                          label="this work: P4F + REVE ensemble, 95 % interval")]
    handles += [plt.Line2D([], [], color="none", marker=m, ms=9, mfc=c, mec=INK, label=lab)
                for lab, c, m in PUBLISHED_STYLE.values()]
    axes[0].legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    axes[0].set_xlim(1.5, 14.0)
    axes[1].set_xlim(-0.2, 1.0)
    fig.tight_layout()
    panel_labels(list(axes))
    assert_max_columns(fig)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", required=True, help="folder with main.csv and binned.csv (tech_report_fm_tables.py)")
    ap.add_argument("--model-table", required=True, help="model_table.csv (report_model_table.py), for E2L")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    main_ = pd.read_csv(os.path.join(args.tables, "main.csv"), index_col=0)
    binned = pd.read_csv(os.path.join(args.tables, "binned.csv"))
    t = pd.read_csv(args.model_table)
    e2l = t[(t.model == "E2L") & (t.group == "all")].set_index("cohort")
    mae_bars(os.path.join(args.out_dir, "fig_final_mae.png"), main_, e2l)
    pred_vs_age(os.path.join(args.out_dir, "fig_final_pred_vs_age.png"), binned)
    sota(os.path.join(args.out_dir, "fig_sota.png"), main_)


if __name__ == "__main__":
    main()

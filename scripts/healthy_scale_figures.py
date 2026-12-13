#!/usr/bin/env python
"""Figures of ``docs/healthy_scale_followup.md`` from the aggregate tables of
``scripts/healthy_scale_report.py`` (``docs/data/healthy_scale/``):

* ``fig_2_1_groups.png``     (a) gap of every Harvard group against the healthy curve, Eq. (2.3),
                             (b) the same for dementia and stroke per age range
* ``fig_2_2_contrasts.png``  matched contrasts, Eq. (2.4): (a) dementia and stroke, (b) each without
                             the other diagnosis
* ``fig_3_1_readouts.png``   (a) the contrast to headache / sleep patients per read-out, for the
                             distance and for the diagnosis scores, in units of the reference
                             spread, Eq. (3.9), (b) the age read-outs' paired difference to the plain
                             model, Eq. (3.10)
* ``fig_3_2_scale.png``      (a) slope of the reference gap on the age per read-out, Eq. (3.8),
                             (b) MAE on the reference recordings

    python scripts/healthy_scale_figures.py --tables docs/data/healthy_scale --out docs/figures/healthy_scale
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from labram.eval.age_plots import assert_max_columns, panel_labels  # noqa: E402

# one colour and one marker per entity, the same in every panel
DEMENTIA, STROKE = ("#257de0", "o", "dementia"), ("#f47230", "s", "stroke")
HARVARD, TEMPLE = ("#00b894", "D", "Harvard"), ("#f2a600", "^", "Temple")
OTHER = ("#666666", "o", "other groups")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("stroke", "stroke"), ("ms", "multiple sclerosis"), ("dementia", "dementia"),
          ("movement_and_cerebellar_disorders", "movement disorders"), ("depression", "depression"),
          ("intracranial_and_spinal_tumors", "tumours"), ("unknown", "no report, no diagnosis"),
          ("electrographic_seizure", "electrographic seizure"), ("outside", "all outside the reference"),
          ("headache_disorders", "headache disorders"), ("sleep_disorders", "sleep disorders"),
          ("epilepsy", "epilepsy")]
RANGES = ["18-59", "60-69", "70-79", "80+"]
CONTRASTS = [("headache or sleep", "headache or\nsleep disorder"), ("any other patient", "any other\npatient"),
             ("reference", "healthy\nreference"), ("unknown", "no report,\nno diagnosis")]
READOUTS = [("plain", "plain model"), ("refit", "refit, all recordings"), ("cascade", "labels as inputs"),
            ("balanced", "labels + age-balanced"), ("healthy", "healthy reference only"),
            ("healthy_own", "healthy reference, own source"), ("trajectory", "healthy trajectory")]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _finish(fig, axes, path):
    fig.tight_layout()
    panel_labels(axes)
    assert_max_columns(fig)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def _dot(ax, x, y, lo, hi, style, label=None, horizontal=True, filled=True):
    colour, marker, _ = style
    err = [[x - lo], [hi - x]] if horizontal else [[y - lo], [hi - y]]
    ax.errorbar(x, y, fmt=marker, color=colour, markersize=7, linewidth=1.6, capsize=0, label=label,
                markeredgecolor="white" if filled else colour, markerfacecolor=colour if filled else "white",
                markeredgewidth=1.0 if filled else 1.4, **({"xerr": err} if horizontal else {"yerr": err}))


def figure_groups(tables, path):
    g = pd.read_csv(os.path.join(tables, "groups.csv"))
    g = g[(g["model"] == "P4F") & (g["family"] == "harvard")].set_index("group")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    ax = axes[0]
    seen = set()
    for k, (key, label) in enumerate(GROUPS):
        style = {"dementia": DEMENTIA, "stroke": STROKE}.get(key, OTHER)
        r = g.loc[key]
        _dot(ax, r["adj"], len(GROUPS) - 1 - k, r["adj_lo"], r["adj_hi"], style,
             label=None if style[2] in seen else style[2])
        seen.add(style[2])
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_yticks(range(len(GROUPS)))
    ax.set_yticklabels([label for _, label in GROUPS][::-1], color=INK, fontsize=9)
    ax.set_xlabel("gap against the healthy curve (years)", color=INK)
    ax.set_title("Harvard groups, plain model, out of fold", color=INK, fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("dementia", "stroke", "other groups")]
    ax.legend([handles[k] for k in order], [labels[k] for k in order], frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax = axes[1]
    for style, shift in ((DEMENTIA, -0.08), (STROKE, +0.08)):
        for k, band in enumerate(RANGES):
            r = g.loc[f"{style[2]} {band}"]
            _dot(ax, k + shift, r["adj"], r["adj_lo"], r["adj_hi"], style, label=style[2] if k == 0 else None,
                 horizontal=False)
    ax.axhline(0, color=MUTED, linewidth=1.0)
    ax.set_xticks(range(len(RANGES)))
    ax.set_xticklabels(RANGES, color=INK)
    ax.set_xlabel("age (years)", color=INK)
    ax.set_ylabel("gap against the healthy curve (years)", color=INK)
    ax.set_title("By age range", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax)
    _finish(fig, axes, path)


def _contrast_panel(ax, c, targets, title, value="diff", contrasts=CONTRASTS):
    for (target, style), shift in zip(targets, (+0.14, -0.14)):
        rows = c[c["target"] == target].set_index("contrast")
        for k, (key, _) in enumerate(contrasts):
            if key not in rows.index:
                continue
            r = rows.loc[key]
            _dot(ax, r[value], len(contrasts) - 1 - k + shift, r[f"{value}_lo"], r[f"{value}_hi"], style,
                 label=style[2] if k == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_yticks(range(len(contrasts)))
    ax.set_yticklabels([label for _, label in contrasts][::-1], color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11)
    _style(ax)


def figure_contrasts(tables, path):
    c = pd.read_csv(os.path.join(tables, "contrasts.csv"))
    c = c[(c["model"] == "P4F") & (c["family"] == "harvard")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharex=True)
    _contrast_panel(axes[0], c, [("dementia", DEMENTIA), ("stroke", STROKE)], "All recordings of the group")
    _contrast_panel(axes[1], c, [("dementia, no stroke", DEMENTIA), ("stroke, no dementia", STROKE)],
                    "Without the other of the two diagnoses")
    for ax in axes:
        ax.set_xlabel("gap of the group minus gap of the comparison group,\nsame age, sex and source (years)", color=INK)
    axes[0].set_ylabel("comparison group", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    _finish(fig, axes, path)


def figure_readouts(tables, path):
    c = pd.read_csv(os.path.join(tables, "readout_contrasts.csv"))
    c = c[(c["family"] == "harvard") & (c["contrast"] == "headache or sleep")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    targets = (("dementia", DEMENTIA), ("stroke", STROKE))
    ax = axes[0]                                                    # Eq. (3.9), the scores included
    rows_a = READOUTS + [("distance", "distance from the trajectory"), ("score", "diagnosis score")]
    for (target, style), shift in zip(targets, (+0.14, -0.14)):
        rows = c[c["target"] == target].set_index("model")
        for k, (key, _) in enumerate(rows_a):
            r = rows.loc[f"score_{target}" if key == "score" else key]
            _dot(ax, r["std"], len(rows_a) - 1 - k + shift, r["std_lo"], r["std_hi"], style,
                 label=style[2] if k == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_yticks(range(len(rows_a)))
    ax.set_yticklabels([label for _, label in rows_a][::-1], color=INK, fontsize=9)
    ax.set_title("Contrast to headache / sleep patients", color=INK, fontsize=11)
    ax.set_xlabel("contrast in units of the spread of healthy people", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax)
    ax = axes[1]                                                    # Eq. (3.10), the age read-outs
    rows_b = READOUTS[1:]
    for (target, style), shift in zip(targets, (+0.14, -0.14)):
        rows = c[c["target"] == target].set_index("model")
        for k, (key, _) in enumerate(rows_b):
            r = rows.loc[key]
            _dot(ax, r["std_vs_plain"], len(rows_b) - 1 - k + shift, r["std_vs_plain_lo"], r["std_vs_plain_hi"], style,
                 label=style[2] if k == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_yticks(range(len(rows_b)))
    ax.set_yticklabels([label for _, label in rows_b][::-1], color=INK, fontsize=9)
    ax.set_title("Age read-outs: difference to the plain model", color=INK, fontsize=11)
    ax.set_xlabel("difference to the plain model (same units)", color=INK)
    _style(ax)
    _finish(fig, axes, path)


def figure_scale(tables, path):
    s = pd.read_csv(os.path.join(tables, "readout_scale.csv"))
    s = s[s["subset"] == "reference"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, value, title, xlabel in (
            (axes[0], "slope", "Pull towards the mean age", "slope of the reference gap on the age (years per year)"),
            (axes[1], "mae", "Accuracy on the healthy reference", "MAE on reference recordings (years)")):
        for (family, style), shift in zip((("harvard", HARVARD), ("temple", TEMPLE)), (+0.14, -0.14)):
            rows = s[s["family"] == family].set_index("readout")
            for k, (key, _) in enumerate(READOUTS):
                ax.plot(rows.loc[key, value], len(READOUTS) - 1 - k + shift, style[1], color=style[0], markersize=8,
                        markeredgecolor="white", markeredgewidth=1.0, label=style[2] if k == 0 else None)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel(xlabel, color=INK)
        _style(ax)
    axes[0].axvline(0, color=MUTED, linewidth=1.0)
    axes[0].set_yticks(range(len(READOUTS)))
    axes[0].set_yticklabels([label for _, label in READOUTS][::-1], color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    _finish(fig, axes, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="docs/data/healthy_scale")
    ap.add_argument("--out", default="docs/figures/healthy_scale")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    figure_groups(args.tables, os.path.join(args.out, "fig_2_1_groups.png"))
    figure_contrasts(args.tables, os.path.join(args.out, "fig_2_2_contrasts.png"))
    if os.path.exists(os.path.join(args.tables, "readout_contrasts.csv")):
        figure_readouts(args.tables, os.path.join(args.out, "fig_3_1_readouts.png"))
        figure_scale(args.tables, os.path.join(args.out, "fig_3_2_scale.png"))


if __name__ == "__main__":
    main()

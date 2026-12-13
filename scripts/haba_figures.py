#!/usr/bin/env python
"""Figures of the healthy-anchored brain-age result (docs/healthy_anchored_brain_age.md, Section 6).

Reads the aggregate tables of ``scripts/haba_report.py`` (``docs/data/healthy_anchored/``) and writes

* ``fig_6_1_gap.png``    (a) the adjusted gap of Eq. (4.1) within Harvard on the test split for the
                         plain model and the healthy-scale age, (b) the paired difference of Eq. (6.1)
                         on the test split and the validation fold
* ``fig_6_2_scale.png``  (a) the mean gap of the healthy reference recordings per age band,
                         (b) the validation MAE per epoch of the three runs

    python scripts/haba_figures.py --tables docs/data/healthy_anchored --out docs/figures/healthy_anchored
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from labram.eval.age_plots import assert_max_columns, panel_labels  # noqa: E402

RUN, REF, CASCADE = "P4FA_LN_L1", "P4F_LN_L1", "P4FCT_LN_L1"
# one colour and one marker per model, the same in every panel
STYLE = {"plain": ("#257de0", "o", f"plain model ({REF})"),
         "scale": ("#f47230", "s", "healthy-scale age $B$"),
         "calendar": ("#00b894", "D", "calendar-age prediction $\\hat{a}$"),
         "cascade": ("#f2a600", "^", f"cascade run ({CASCADE})")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("dementia", "dementia"), ("stroke", "stroke"), ("epilepsy", "epilepsy"),
          ("headache_disorders", "headache disorders"), ("sleep_disorders", "sleep disorders"),
          ("depression", "depression"), ("outside", "all outside the reference"),
          ("unknown", "no report, no diagnosis")]
BANDS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"]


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


def _points(ax, rows, key, value, offset):
    """Dots with a 95 % interval per group of ``GROUPS`` (top to bottom)."""
    colour, marker, label = STYLE[key]
    y = [len(GROUPS) - 1 - k + offset for k in range(len(GROUPS))]
    x = [rows.loc[g, value] for g, _ in GROUPS]
    lo = [rows.loc[g, value] - rows.loc[g, "lo"] for g, _ in GROUPS]
    hi = [rows.loc[g, "hi"] - rows.loc[g, value] for g, _ in GROUPS]
    ax.errorbar(x, y, xerr=[lo, hi], fmt=marker, color=colour, markersize=7, linewidth=1.6, capsize=0,
                markeredgecolor="white", markeredgewidth=1.0, label=label)


def figure_gap(tables: str, path: str):
    gap = pd.read_csv(os.path.join(tables, "gap_test.csv"))
    gap = gap[(gap["family"] == "harvard") & gap["kind"].isin(["reference", "pathology"])]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    ax = axes[0]
    _points(ax, gap[gap["model"] == REF].set_index("group"), "plain", "adj", +0.16)
    _points(ax, gap[gap["model"] == f"{RUN} normal"].set_index("group"), "scale", "adj", -0.16)
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_yticks(range(len(GROUPS)))
    ax.set_yticklabels([label for _, label in GROUPS][::-1], color=INK, fontsize=10)
    ax.set_xlabel("adjusted gap against healthy recordings of the same age (years)", color=INK)
    ax.set_title("Adjusted gap, Harvard, test split", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)

    ax = axes[1]
    contrast = f"{RUN} normal - {REF}"
    colour, marker, _ = STYLE["scale"]                       # one quantity on two sets: filled = test, open = validation
    for split, label, offset, face in (("test", "test split", +0.16, colour), ("val", "validation fold", -0.16, "white")):
        d = pd.read_csv(os.path.join(tables, f"gap_diff_{split}.csv"))
        d = d[(d["family"] == "harvard") & d["kind"].isin(["reference", "pathology"]) & (d["contrast"] == contrast)]
        rows = d.set_index("group")
        y = [len(GROUPS) - 1 - k + offset for k in range(len(GROUPS))]
        x = [rows.loc[g, "diff"] for g, _ in GROUPS]
        ax.errorbar(x, y, xerr=[[rows.loc[g, "diff"] - rows.loc[g, "lo"] for g, _ in GROUPS],
                                [rows.loc[g, "hi"] - rows.loc[g, "diff"] for g, _ in GROUPS]],
                    fmt=marker, color=colour, markersize=7, linewidth=1.6, markerfacecolor=face,
                    markeredgecolor=colour if face == "white" else "white", markeredgewidth=1.4 if face == "white" else 1.0,
                    label=label)
    ax.axvline(0, color=MUTED, linewidth=1.0)
    ax.set_xlabel("healthy-scale age minus plain model, adjusted gap (years)", color=INK)
    ax.set_title("Change against the plain model on the same recordings", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    _finish(fig, axes, path)


def figure_scale(tables: str, path: str):
    gap = pd.read_csv(os.path.join(tables, "gap_test.csv"))
    ref = gap[(gap["family"] == "all") & (gap["kind"] == "reference_age")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for key, model in (("plain", REF), ("calendar", f"{RUN} factual"), ("scale", f"{RUN} normal")):
        colour, marker, label = STYLE[key]
        rows = ref[ref["model"] == model].set_index("group")
        ax.plot(range(len(BANDS)), [rows.loc[b, "gap"] for b in BANDS], marker=marker, color=colour, linewidth=2,
                markersize=7, markeredgecolor="white", markeredgewidth=1.0, label=label)
    ax.axhline(0, color=MUTED, linewidth=1.0)
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels([b.replace("-", "–") for b in BANDS])
    ax.set_xlabel("age band (years)", color=INK)
    ax.set_ylabel("mean of prediction minus age (years)", color=INK)
    ax.set_title("Healthy reference recordings, test split", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)

    ax = axes[1]
    epochs = pd.read_csv(os.path.join(tables, "epochs.csv"))
    for key, run, label in (("plain", REF, STYLE["plain"][2]), ("cascade", CASCADE, STYLE["cascade"][2]),
                            ("calendar", RUN, f"anchored run, $\\hat{{a}}$ ({RUN})")):
        colour, marker, _ = STYLE[key]
        e = epochs[epochs["run"] == run].sort_values("epoch")
        ax.plot(e["epoch"], e["val_mae"], color=colour, linewidth=2, marker=marker, markersize=5,
                markeredgecolor="white", markeredgewidth=0.8, label=label)
    ax.set_xlabel("epoch (0–7 window, 8 attention only, 9–16 joint)", color=INK)
    ax.set_ylabel("validation MAE (years)", color=INK)
    ax.set_title("Calendar-age error per epoch, validation fold", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax)
    _finish(fig, axes, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", default="docs/data/healthy_anchored")
    ap.add_argument("--out", default="docs/figures/healthy_anchored")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    figure_gap(args.tables, os.path.join(args.out, "fig_6_1_gap.png"))
    figure_scale(args.tables, os.path.join(args.out, "fig_6_2_scale.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

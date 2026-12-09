#!/usr/bin/env python
"""The window-feature figures of the technical report (``docs/tech_report/``, Section 4.4).

* ``fig_window_features.png``: the feature space on one 10 s window. The spectrum of one channel
  with the bands and the spectral features read from it, the log power in 1 Hz bins of every
  channel, the covariance of one band and its tangent-space matrix, the two connectivity measures,
  and the whole standardised vector by feature family.
* ``fig_window_features_use.png``: two classical age markers against age, how strongly each family
  follows age (one value per person), and how much of the trained projection's weight each family
  holds in the five fold models.

The windows and the per-person values come from the Dortmund Vital Study (OpenNeuro ds005385, CC0),
the cohort that may be shown recording by recording; the features are computed by the model's own
module with the reference matrices and the standardisation of the fold-0 checkpoint. Helpers and
the choice of the example people are those of ``scripts/window_feature_figures.py``.

    python scripts/tech_report_feature_figures.py \\
        --runs /data/runs/heedb/feature_candidates/runs/P4F_LN_L1{,_f1,_f2,_f3,_f4} \\
        --cohort /data/datasets/EEG-public/DORTMUND/cohorts/dortmund_v1 --out-dir docs/tech_report \\
        --numbers docs/data/external_eval/tech_report/window_features.csv
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import window_feature_figures as wf  # noqa: E402

from labram.eval.age_plots import assert_max_columns, panel_labels  # noqa: E402
from labram.layers.window_features import BANDS, FILTERBANK, N_CHANNELS  # noqa: E402

BAND_FILL = ["#f9e79f", "#d5f5e3", "#d6eaf8", "#fadbd8", "#e8daef"]
SHORT = {"spectral": "spectral", "1 Hz bins": "1 Hz bins", "time domain": "time domain",
         "covariance (tangent)": "band covariances", "connectivity": "connectivity"}


def finish(fig, path, axes):
    fig.tight_layout()
    panel_labels(axes)
    assert_max_columns(fig)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def weight_share(runs, fam):
    """Share of the projection's squared weight per feature family, one row per fold model.

    The inputs of the projection are standardised (unit variance over training windows), so the
    squared weights of a column measure how much of the projected value that feature carries."""
    rows = []
    for run in runs:
        state = torch.load(os.path.join(run, "checkpoint-best.pth"), map_location="cpu", weights_only=False)["model"]
        energy = state["window_feat.proj.weight"].double().pow(2).sum(0).numpy()
        rows.append({f: float(energy[fam == f].sum() / energy.sum()) for f, _ in wf.FAMILIES})
    return pd.DataFrame(rows)


def feature_space(path, cohort, freqs, W):
    """One window through every feature family (person A, eyes closed; person B's spectrum for contrast)."""
    names, keys = cohort.names, list(W)
    a, b = keys[0], keys[2]
    o1 = names.index("O1")
    fig = plt.figure(figsize=(14, 19))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1.15, 1.15, 0.7])
    axes = [fig.add_subplot(gs[r, c]) for r in range(3) for c in range(2)] + [fig.add_subplot(gs[3, :])]

    ax, core = axes[0], W[a]["core"][o1]
    ax.loglog(freqs, W[a]["psd"][o1], color="#17202a", lw=1.5, label=f"person A, {W[a]['age']:.0f} years")
    ax.loglog(freqs, W[b]["psd"][o1], color="#a04000", lw=1.2, label=f"person B, {W[b]['age']:.0f} years")
    ax.loglog(freqs, 10 ** (core[16] - core[15] * np.log10(freqs)), color="#c0392b", ls="--", lw=1.3,
              label=f"1/f fit of A, exponent {core[15]:.2f}")
    for (name, (lo, hi)), col in zip(BANDS.items(), BAND_FILL):
        ax.axvspan(lo, hi, color=col, alpha=0.6, lw=0)
        ax.text(np.sqrt(lo * hi), 0.97, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.axvline(core[14], color="#1f618d", lw=1.2, label=f"peak alpha frequency of A, {core[14]:.1f} Hz")
    ax.axvline(core[12], color="#7d3c98", lw=1.2, ls=":", label=f"95 % spectral edge of A, {core[12]:.1f} Hz")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power spectral density at O1 (µV²/Hz)")
    ax.set_title("Spectrum of one channel and its spectral features")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    im = ax.imshow(W[a]["core"][:, 17:61], aspect="auto", cmap="viridis", extent=[1, 45, N_CHANNELS - 0.5, -0.5])
    ax.set_yticks(range(N_CHANNELS), names, fontsize=7)
    ax.set_xlabel("frequency bin (Hz)")
    ax.set_title("Log power in 1 Hz bins, 19 channels")
    fig.colorbar(im, ax=ax, label="log10 µV²")

    def matrix(ax, m, title, cmap, label, sym, ticks=True):
        lim = np.abs(m).max()
        im = ax.imshow(m, cmap=cmap, vmin=-lim if sym else 0, vmax=lim)
        if ticks:
            ax.set_xticks(range(N_CHANNELS), names, rotation=90, fontsize=7)
            ax.set_yticks(range(N_CHANNELS), names, fontsize=7)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=label, fraction=0.046)

    band = list(FILTERBANK).index("alpha")
    matrix(axes[2], W[a]["cov19"][band], "Covariance of the channels, alpha band", "RdBu_r", "µV²", True)
    matrix(axes[3], W[a]["tangent"][band], "Its tangent-space matrix", "RdBu_r",
           "log ratio to the typical training window", True, ticks=False)
    axes[3].set_xlabel("direction of the 18-dimensional basis")
    axes[3].set_ylabel("direction of the 18-dimensional basis")
    cb = list(BANDS).index("alpha")
    matrix(axes[4], wf.pair_matrix(W[a]["conn"][cb, 0]), "Imaginary coherence, alpha band", "magma",
           "imaginary coherence", False)
    matrix(axes[5], wf.pair_matrix(W[a]["conn"][cb, 1]), "Coherence, alpha band", "magma", "coherence", False)

    ax = axes[6]
    fam, _ = wf.feature_layout(names)
    for f, col in wf.FAMILIES:
        m = np.flatnonzero(fam == f)
        ax.scatter(m, W[a]["z"][m], s=1.5, color=col, label=f"{SHORT[f]} ({len(m):,})")
    for f in ("covariance (tangent)", "connectivity"):
        ax.axvline(np.flatnonzero(fam == f)[0], color="#bdc3c7", lw=0.8)
    ax.set_ylim(-6.5, 6.5)
    ax.set_xlim(0, len(fam))
    ax.set_xlabel("feature index (per-channel features of the 19 channels, then covariances, then connectivity)")
    ax.set_ylabel("standardised value")
    ax.set_title("The 4,028 standardised values of the window, by feature family")
    ax.legend(markerscale=6, fontsize=8, ncol=5, loc="lower center")
    finish(fig, path, axes)


def feature_use(path, cohort, people, raw, std, fam, shares):
    """Two age markers per person, |rho| with age per family, and the projection weight per family."""
    names = cohort.names
    post = [names.index(c) for c in wf.POSTERIOR]
    paf = raw[:, [c * 68 + 14 for c in post]].mean(1)
    slope = raw[:, [c * 68 + 15 for c in range(N_CHANNELS)]].mean(1)
    age = people.age.reset_index(drop=True)
    rho = pd.DataFrame(std).corrwith(age, method="spearman").to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    numbers = []
    for ax, v, label, title in ((axes[0, 0], paf, "peak alpha frequency (Hz)", "Peak alpha frequency, posterior channels"),
                                (axes[0, 1], slope, "1/f exponent", "1/f exponent, mean of the 19 channels")):
        r = float(pd.Series(v).corr(age, method="spearman"))
        numbers.append({"quantity": title, "value": r})
        ax.scatter(age, v, s=7, alpha=0.5, color="#2e86c1")
        ax.set_xlabel("age (years)")
        ax.set_ylabel(label)
        ax.set_title(title)
        ax.text(0.98, 0.95, f"Spearman ρ = {r:+.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=10)

    ax = axes[1, 0]
    bp = ax.boxplot([np.abs(rho[fam == f]) for f, _ in wf.FAMILIES], vert=False, patch_artist=True, showfliers=False,
                    tick_labels=[SHORT[f] for f, _ in wf.FAMILIES])
    for patch, (_, col) in zip(bp["boxes"], wf.FAMILIES):
        patch.set_facecolor(col)
    ax.invert_yaxis()
    ax.set_xlabel("|Spearman ρ| of a feature with age")
    ax.set_title("How strongly single features follow age")

    ax = axes[1, 1]
    y = np.arange(len(wf.FAMILIES))
    mean = shares.mean().to_numpy() * 100
    err = np.stack([mean - shares.min().to_numpy() * 100, shares.max().to_numpy() * 100 - mean])
    count = np.array([(fam == f).mean() * 100 for f, _ in wf.FAMILIES])
    ax.barh(y, mean, color=[c for _, c in wf.FAMILIES], xerr=err, error_kw={"lw": 1.2, "capsize": 3},
            label="share of the projection's squared weight")
    ax.scatter(count, y, marker="D", s=46, color="white", edgecolor="#17202a", zorder=3,
               label="share of the 4,028 features")
    for yi, m, c in zip(y, mean, count):
        ax.text(max(m, c) + 2, yi, f"{m:.0f} %", fontsize=9, va="center")
    ax.set_yticks(y, [SHORT[f] for f, _ in wf.FAMILIES])
    ax.invert_yaxis()
    ax.set_xlim(0, 62)
    ax.set_xlabel("per cent")
    ax.set_title("What the trained projection reads")
    ax.legend(fontsize=8, loc="upper right")
    finish(fig, path, list(axes.ravel()))

    for (f, _), c in zip(wf.FAMILIES, count):
        numbers.append({"quantity": f"{SHORT[f]}: features", "value": int((fam == f).sum())})
        numbers.append({"quantity": f"{SHORT[f]}: share of the features (%)", "value": float(c)})
        numbers.append({"quantity": f"{SHORT[f]}: median |rho| with age", "value": float(np.median(np.abs(rho[fam == f])))})
        numbers.append({"quantity": f"{SHORT[f]}: weight share, fold mean (%)", "value": float(shares[f].mean() * 100)})
        numbers.append({"quantity": f"{SHORT[f]}: weight share, fold min (%)", "value": float(shares[f].min() * 100)})
        numbers.append({"quantity": f"{SHORT[f]}: weight share, fold max (%)", "value": float(shares[f].max() * 100)})
    numbers.append({"quantity": "people", "value": len(people)})
    return numbers


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="fold folders with checkpoint-best.pth, fold 0 first")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--numbers", required=True, help="CSV of the numbers quoted in the report text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    branch = wf.load_branch(args.runs[0], args.device)
    cohort = wf.Cohort(args.cohort)
    people, raw, std, _ = wf.per_person(cohort, branch, args.device)
    W = wf.example_windows(cohort, people, wf.pick_people(people, raw, cohort.names), branch, args.device)
    fam, _ = wf.feature_layout(cohort.names)
    feature_space(os.path.join(args.out_dir, "fig_window_features.png"), cohort,
                  branch.extract.freqs.cpu().numpy(), W)
    numbers = feature_use(os.path.join(args.out_dir, "fig_window_features_use.png"), cohort, people, raw, std, fam,
                          weight_share(args.runs, fam))
    keys = list(W)
    numbers += [{"quantity": "age of person A", "value": W[keys[0]]["age"]},
                {"quantity": "age of person B", "value": W[keys[2]]["age"]}]
    pd.DataFrame(numbers).to_csv(args.numbers, index=False)
    print(pd.DataFrame(numbers).to_string(index=False))


if __name__ == "__main__":
    main()

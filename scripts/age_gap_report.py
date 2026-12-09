"""Tables and the figure of ``docs/age_gap_penalty_results.md`` from the saved comparison.

Reads the head-only check (``scripts/age_gap_penalty_check.py``: ``head_check.csv``,
``head_check_summary.csv``), the comparison of the penalty run with its control
(``scripts/age_gap_compare.py``: ``fold<k>/sets.csv``, ``bands.csv``, ``bias.csv``,
``recalibration.csv``, ``mapping.csv``) and the per-epoch logs of the runs, and writes

* ``fold<k>/curves.csv``   validation / test / training MAE and the training covariance per epoch;
* ``fold<k>/tables.md``    the document's tables as Markdown (pasted into the doc);
* ``<figures>/fold<k>_result.png``   (a) MAE per epoch, (b) change of the MAE per age group.

    R=/data/runs/heedb
    PYTHONPATH=$PWD .venv/bin/python scripts/age_gap_report.py --fold 0 \\
        --log "P4=$R/mil_phased_cv/P4_L1/fold_0/cv/fold_0/log.txt" \\
        --log "control=$R/age_gap/P4AG0_L1/cv/fold_0/log.txt" --log "penalty=$R/age_gap/P4AG1_L1/cv/fold_0/log.txt"
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402
from labram.eval.age_plots import assert_max_columns, panel_labels  # noqa: E402

COLOR = {"P4": "#666666", "control": "#257de0", "penalty": "#f47230"}
TEST, FOUR = "Temple + Harvard", "TDBRAIN, LEMON, Dortmund, SRM"
BANDS = [b[2] for b in fc.BANDS]
SHORT = {TEST: "Test split", FOUR: "External cohorts"}
HEAD_MAX_WEIGHT = 5.0        # the per-age-group table leaves out larger weights (the fit breaks down)


def curves(logs: dict, start: int) -> pd.DataFrame:
    """One row per run and epoch from ``start`` on: the logged MAEs and the training covariance."""
    keys = {"val_mae": "validation MAE", "test_mae": "test MAE", "train_mae": "training MAE",
            "train_eval_mae": "training recordings MAE", "train_age_gap_cov": "training covariance"}
    rows = []
    for name, path in logs.items():
        for line in open(path):
            if not line.strip().startswith("{"):
                continue
            r = json.loads(line)
            if r.get("epoch") is None or r["epoch"] < start:
                continue
            rows.append({"run": name, "epoch": int(r["epoch"]),
                         **{new: r.get(old, np.nan) for old, new in keys.items()}})
    return pd.DataFrame(rows)


def ci(frame: pd.DataFrame, key: str, digits: int = 2) -> list:
    """'d [lo, hi]' strings of the columns ``key``, ``key lo``, ``key hi`` (empty for suppressed rows)."""
    sign = lambda v: f"{v:+.{digits}f}".replace("-", "−")  # noqa: E731
    return [f"{sign(d)} [{sign(lo)}, {sign(hi)}]" if pd.notna(d) else "–"
            for d, lo, hi in zip(frame[key], frame[key + " lo"], frame[key + " hi"])]


def counts(frame: pd.DataFrame) -> dict:
    return {"n": [f"{int(v):,}" for v in frame["n"]], "People": [f"{int(v):,}" for v in frame["People"]]}


def tables(data: str, fold_dir: str, cv: pd.DataFrame) -> str:
    out = []
    add = lambda title, df, digits=2, index=False: out.append(  # noqa: E731
        f"#### {title}\n\n{fc.md_table(df, index=index, digits=digits)}\n")

    s = pd.read_csv(os.path.join(data, "head_check_summary.csv"))
    add("Head-only check: one row per weight", pd.DataFrame({
        "Weight": [f"{w:g}" for w in s["weight"]], "Running covariance": s["running covariance (z)"].round(3),
        "Slope, validation": s["slope, validation"].round(3), "Slope, test": s["slope, test"].round(3),
        "MAE, validation": s["MAE, validation"], "MAE, test": s["MAE, test"],
        "MAE, test, recalibrated": s["MAE, test, recalibrated"]}), digits=3)

    h = pd.read_csv(os.path.join(data, "head_check.csv"))
    h = h[h.variant == "as predicted"]
    rows = ["all"] + BANDS
    base = h[h.weight == 0].set_index("ages")
    t = pd.DataFrame({"Ages": rows, "MAE at 0": [base.loc[a, "MAE"] for a in rows]})
    for w in sorted(w for w in set(h.weight) if 0 < w <= HEAD_MAX_WEIGHT):
        x = h[h.weight == w].set_index("ages")
        t[f"Δ at {w:g}"] = [x.loc[a, "delta [95 % CI]"] if a in x.index else "–" for a in rows]
    add("Head-only check: change of the test MAE per age group against weight 0", t)

    rec = pd.read_csv(os.path.join(fold_dir, "recalibration.csv")).set_index("model")
    last = cv[cv.epoch == cv.epoch.max()].set_index("run")
    best = {r: int(rec.loc[r, "selected epoch"]) for r in ("control", "penalty")}
    best["P4"] = int(cv[cv.run == "P4"].sort_values("validation MAE").epoch.iloc[0])
    at = {r: cv[(cv.run == r) & (cv.epoch == e)].iloc[0] for r, e in best.items()}
    add("The three runs", pd.DataFrame({
        "Run": list(at), "Selected epoch": [str(best[r]) for r in at],
        "Validation MAE": [at[r]["validation MAE"] for r in at], "Test MAE": [at[r]["test MAE"] for r in at],
        "Training recordings MAE": [at[r]["training recordings MAE"] for r in at],
        "Training covariance, last epoch": [f"{last.loc[r, 'training covariance']:+.3f}".replace("-", "−")
                                            if pd.notna(last.loc[r, "training covariance"]) else "–" for r in at]}))

    sets = pd.read_csv(os.path.join(fold_dir, "sets.csv"), index_col=0)
    add("MAE per set", pd.DataFrame({
        "Set": sets.index, **counts(sets), "P4": sets["P4"], "Control": sets["control"], "Penalty": sets["penalty"],
        "Δ penalty − control": ci(sets, "Δ penalty − control"), "Δ control − P4": ci(sets, "Δ control − P4")}))

    bands = pd.read_csv(os.path.join(fold_dir, "bands.csv"), index_col=0)
    bias = pd.read_csv(os.path.join(fold_dir, "bias.csv"), index_col=0)
    idx = [f"{g}|{b}" for g in (TEST, FOUR) for b in BANDS + ["all"]]
    b = bands.loc[idx]
    where = {"Set": [SHORT[i.split("|")[0]] for i in idx], "Ages": [i.split("|")[1] for i in idx]}
    add("MAE per age group", pd.DataFrame({
        **where, **counts(b), "Control": b["control"].values, "Penalty": b["penalty"].values,
        "Δ penalty − control": ci(b, "Δ penalty − control"), "Δ control − P4": ci(b, "Δ control − P4")}))
    add("Mean signed error per age group", pd.DataFrame({
        **where, "P4": bias.loc[idx, "bias P4"].values, "Control": bias.loc[idx, "bias control"].values,
        "Penalty": bias.loc[idx, "bias penalty"].values,
        "Penalty − control": [f"{v:+.2f}".replace("-", "−")
                              for v in bias.loc[idx, "bias penalty"] - bias.loc[idx, "bias control"]]}))

    sl = bias.loc[list(sets.index)]
    add("Slope of the error on age per set", pd.DataFrame({
        "Set": sl.index, "P4": sl["slope P4"], "Control": sl["slope control"], "Penalty": sl["slope penalty"],
        "Change penalty − control": ci(sl.rename(columns={"slope change": "c", "slope change lo": "c lo",
                                                          "slope change hi": "c hi"}), "c", digits=3)}), digits=3)

    idx = [f"{TEST}|{b}" for b in ["all"] + BANDS] + [f"{FOUR}|all", f"{FOUR}|70+"]
    names = [f"Test, {i.split('|')[1]}" for i in idx[:7]] + ["Four external cohorts, all", "Four external cohorts, 70+"]
    r = pd.concat([bands.loc[idx], sets.loc[[fc.NAME[c] for c in ("tdbrain", "lemon", "dortmund", "srm", "chbp")]]])
    add("Is the penalty more than a remapping of the control's output?", pd.DataFrame({
        "Set": names + list(r.index[len(idx):]),
        "Δ penalty − control": ci(r, "Δ penalty − control"),
        "Δ penalty − control, recalibrated": ci(r, "Δ penalty − control, recal"),
        "Δ both recalibrated": ci(r, "Δ penalty, recal − control, recal"),
        "Δ penalty − control, mapped": ci(r, "Δ penalty − control, mapped")}))

    m = pd.read_csv(os.path.join(fold_dir, "mapping.csv")).iloc[0]
    add("Recalibration and mapping fitted on the validation fold", pd.DataFrame({
        "Fit": ["Recalibration, control", "Recalibration, penalty", "Mapping control → penalty"],
        "Form": [f"age = {rec.loc[k, 'a']:.2f} + {rec.loc[k, 'b']:.3f} · prediction" for k in ("control", "penalty")]
        + [f"{m['c0']:.2f} + {m['c1']:.3f} p + {m['c2']:.5f} p² {m['c3']:+.6f} p³".replace("-", "−")],
        "Validation MAE before": [rec.loc["control", "validation MAE"], rec.loc["penalty", "validation MAE"], np.nan],
        "Validation MAE after": [rec.loc["control", "validation MAE, recalibrated"],
                                 rec.loc["penalty", "validation MAE, recalibrated"], np.nan]}))
    out.append("Mapping: shift of a prediction of 20 / 40 / 60 / 80 years: "
               + " / ".join(f"{m[f'shift at {a}']:+.2f}".replace("-", "−") for a in (20, 40, 60, 80))
               + f" years; correlation of the two runs' validation predictions {m['correlation of the predictions']:.4f}; "
               f"RMS difference {m['RMS difference, as predicted']:.2f} years as predicted, "
               f"{m['RMS difference, mapped']:.2f} after the mapping.\n")
    return "\n".join(out)


def figure(cv: pd.DataFrame, fold_dir: str, path: str) -> None:
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13})
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4))
    label = {"P4": "original P4 run", "control": "control (weight 0)", "penalty": "penalty (weight 1)"}
    for run in ("P4", "control", "penalty"):
        x = cv[cv.run == run].sort_values("epoch")
        a.plot(x.epoch, x["validation MAE"], color=COLOR[run], lw=2, marker="o", ms=4.5, label=f"{label[run]}, validation")
        a.plot(x.epoch, x["test MAE"], color=COLOR[run], lw=2, ls="--", marker="s", ms=4, label=f"{label[run]}, test")
    a.set_xlabel("Epoch"), a.set_ylabel("MAE (years)"), a.set_title("MAE per epoch of the bag phase")
    a.legend(frameon=False, fontsize=11, ncol=1)
    fc.style(a)
    a.tick_params(labelsize=12)

    bands = pd.read_csv(os.path.join(fold_dir, "bands.csv"), index_col=0)
    series = [(TEST, "Δ penalty − control", "#f47230", "penalty − control, test split", -0.2),
              (FOUR, "Δ penalty − control", "#257de0", "penalty − control, external cohorts", 0.0),
              (TEST, "Δ control − P4", "#999999", "control − original P4, test split", 0.2)]
    pos = np.arange(len(BANDS))
    for group, key, color, lab, shift in series:
        r = bands.loc[[f"{group}|{x}" for x in BANDS]]
        d = r[key].to_numpy()
        b.errorbar(pos + shift, d, yerr=[d - r[key + " lo"].to_numpy(), r[key + " hi"].to_numpy() - d], fmt="o",
                   color=color, ms=6, lw=1.6, capsize=3, label=lab, zorder=3)
    b.axhline(0, color=fc.INK, lw=1)
    b.set_xticks(pos), b.set_xticklabels(BANDS)
    b.set_xlabel("Age group (years)"), b.set_ylabel("Change of the MAE (years)")
    b.set_title("Change of the MAE per age group")
    b.legend(frameon=False, fontsize=11)
    fc.style(b, "y")
    b.tick_params(labelsize=12)
    fig.tight_layout()
    panel_labels([a, b])
    assert_max_columns(fig)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="docs/data/age_gap_penalty")
    ap.add_argument("--figures", default="docs/figures/age_gap_penalty")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--start", type=int, default=9, help="first epoch of the curves (the shared checkpoint)")
    ap.add_argument("--log", action="append", required=True, metavar="P4|control|penalty=LOG")
    args = ap.parse_args()
    logs = dict(x.split("=", 1) for x in args.log)
    if set(logs) != {"P4", "control", "penalty"}:
        ap.error("--log: give P4=, control= and penalty=")
    fold_dir = os.path.join(args.data, f"fold{args.fold}")
    cv = curves(logs, args.start)
    cv.to_csv(os.path.join(fold_dir, "curves.csv"), index=False)
    text = tables(args.data, fold_dir, cv)
    open(os.path.join(fold_dir, "tables.md"), "w").write(text)
    figure(cv, fold_dir, os.path.join(args.figures, f"fold{args.fold}_result.png"))
    print(text)


if __name__ == "__main__":
    main()

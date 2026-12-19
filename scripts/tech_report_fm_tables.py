"""Tables 2, 4, 20, 21, 25, 32 and 33 of the technical report: the report's model, the P4F ensemble (LaBraM
with handcrafted window features, five fold models of P4F_LN_L1), against its predecessor the P4 ensemble and
against published work (Sections 2.2, 2.3), its age-bias corrections (Section 6.3) and pathology gaps (Section
6.1), and the comparison with the REVE encoder and the P4F + REVE ensemble (Section 5.5).

The encoder comparison of ``docs/fm_encoder_summary.md`` (``labram/eval/fm_compare.py``)
re-scored in the technical report's protocol: adults only, the first 5 minutes in-domain,
every window externally, TDBRAIN and Dortmund as sessions (mean of a session's files, the
units of Table 16). CHBP is not a report cohort and is left out of every table. Writes the
intermediate CSVs and ``tables.md`` (the Markdown rows that go into
``docs/tech_report/brain_age_tech_report.src.md``) to ``--out``:

* Table 3 -- the P4 and P4F ensembles by cohort and subset, MAE (R^2), and the paired change
  P4F minus P4 (``main.csv``: MAE with its 95 % interval over people, R^2, mean gap, r;
  ``binned.csv``: mean prediction per 5-year age bin and cohort, the data of the report's
  predicted-against-true-age figure; ``F.csv``: the paired change). ``scripts/tech_report_final_figures.py``
  draws from them;
* Table 2 -- the P4F ensemble against the best published MAE per cohort (``PUBLISHED``, ``main.csv``);
* Table 22 -- the P4F, REVE and P4F + REVE ensembles by cohort and subset, MAE (R^2) and
  the paired-bootstrap Delta against the P4F ensemble (``A.csv``; CBraMod against P4F
  fold 0 in ``D.csv``, quoted in the text);
* Table 23 -- the same by age group, MAE (mean gap) (``B.csv``);
* Table 34 -- the P4F ensemble under each correction (none, lin-all, quad-norm, quad-norm-H,
  quad-ref; ``C.csv`` holds them for all three ensembles);
* Table 35 -- the P4F ensemble by age group under each correction (``Cband_*.csv``);
* Table 27 -- the out-of-fold gap after quad-ref per pathology group and age group, P4F fold
  models (``pathology_p4f.csv``, ``fc.group_band_gap``), and Figure 16 (``--fig-dir``).

Quoted in the text: what the features add, the P4F ensemble against the P4 ensemble and
P4F + REVE against P4 + REVE, per set (``F.csv``) and per age group, and after each
correction (``Fcorr.csv``; the age groups of each healthy external cohort before and after
lin-all in ``Fyoung.csv``).

Usage::

    PYTHONPATH=$PWD .venv/bin/python scripts/tech_report_fm_tables.py \
        --out docs/data/external_eval/tech_report/fm_encoders --fig-dir docs/tech_report
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from external_cohort_table import load_meta  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

M = fc.REPORT                                   # P4Fens, REVEens, P4Fens + REVEens
OLD = [fc.P4ENS, fc.BOTH]                       # the ensembles without the window features
FINAL = [fc.P4ENS, fc.P4FENS]                 # Table 3: the attention ensemble and the report's model
FIGURE = [fc.P4ENS, fc.P4FENS, fc.REVEENS, fc.BOTHF]   # binned.csv / main.csv also hold the encoder comparison
SHORT = {fc.P4ENS: "P4 ens.", fc.P4FENS: "P4F ens.", fc.REVEENS: "REVE ens.", fc.BOTHF: "P4F + REVE ens."}
OPEN_MIN_N = 10                                 # age bins of the open cohorts (no data use agreement) in binned.csv
BIN_WIDTH = {"temple": 10.0, "srm": 10.0}       # years; 5 elsewhere (the small test sets need wider bins)
# Published EEG brain-age results per row of Table 3: (row, study, citation key, protocol, MAE, kind, R^2 or
# None when the paper gives none). ``kind``: "within" = trained and tested on the cohort, "zero-shot" = trained
# elsewhere, "unclear" = protocol not stated for this cohort, "abstract" = conference abstract without a method
# description (never the reference).
PUBLISHED = [
    ("Temple, normal report", "Gemein et al.", "gemein2024revisited", "trained on TUAB normal recordings", 6.60,
     "within", None),
    ("Temple, abnormal report", "Gemein et al.", "gemein2024revisited", "model trained on TUAB normal recordings",
     12.85, "within", None),
    ("TDBRAIN", "Hu et al.", "hu2025neoba", "protocol for TDBRAIN not stated, ages 5–89", 4.95, "unclear", None),
    ("TDBRAIN", "Khayretdinova et al.", "khayretdinova2022tdbrain", "trained on TDBRAIN, ages 5–88", 5.96, "within",
     0.81),
    ("TDBRAIN", "Hajhassani et al.", "hajhassani2026artifact", "zero-shot, healthy 20–90", 8.36, "zero-shot", 0.59),
    ("LEMON", "Engemann et al.", "engemann2022benchmark", "10-fold cross-validation inside LEMON, i.e. out-of-fold "
     "predictions of models trained on the other 90 % of LEMON", 7.75, "within", 0.69),
    ("LEMON", "Hajhassani et al.", "hajhassani2026artifact", "zero-shot", 9.91, "zero-shot", 0.63),
    ("Dortmund", "Hajhassani et al.", "hajhassani2026artifact", "zero-shot, one prediction per person", 7.69,
     "zero-shot", 0.59),
    ("Dortmund", "Azami and Zandbagleh", "azami2025dortmund", "trained on Dortmund, conference abstract", 2.24,
     "abstract", 0.91),
]
SOTA_ROWS = [("Temple, normal report", "Temple, normal report", "in-domain"),
             ("Temple, abnormal report", "Temple, abnormal report", "in-domain"),
             ("Harvard, all", "Harvard", "in-domain"), ("TDBRAIN", "TDBRAIN", "zero-shot"),
             ("LEMON", "LEMON", "zero-shot"), ("Dortmund", "Dortmund", "zero-shot"), ("SRM", "SRM", "zero-shot")]
FEATURE_PAIRS = [(fc.P4FENS, fc.P4ENS), (fc.BOTHF, fc.BOTH)]
FOUR = ["tdbrain", "lemon", "dortmund", "srm"]  # the external cohorts pooled in Tables 18 and 21
CORRECTIONS = ["none", "lin-all", "quad-norm", "quad-norm-H", "quad-ref"]
ROWS = [("Temple, in-domain", "all", "Temple, all"), ("", "normal report", "Temple, normal report"),
        ("", "abnormal report", "Temple, abnormal report"),
        ("Harvard, in-domain", "all", "Harvard, all"), ("", "normal report", "Harvard, normal report"),
        ("", "abnormal report", "Harvard, abnormal report"), ("", "no report", "Harvard, no report"),
        ("Temple + Harvard", "all", "Test, all"),
        ("TDBRAIN, zero-shot (sessions)", "all", "TDBRAIN"), ("", "healthy controls", "TDBRAIN, healthy controls"),
        ("", "patients", "TDBRAIN, patients"),
        ("LEMON, zero-shot", "all, healthy", "LEMON"), ("Dortmund, zero-shot (sessions)", "all, healthy", "Dortmund"),
        ("SRM, zero-shot", "all, healthy", "SRM")]
PATHOLOGY = {"Harvard": ["healthy reference", "normal report", "abnormal report", "epilepsy", "depression",
                         "movement disorders", "stroke", "dementia"],
             "Temple": ["healthy reference", "abnormal report", "epilepsy", "traumatic brain injury", "substance use",
                        "stroke"]}


def sessions(e: pd.DataFrame, cols, meta) -> pd.DataFrame:
    """TDBRAIN and Dortmund: one unit per session, the mean of its files' predictions."""
    out = []
    for c, x in e.groupby("cohort", sort=False):
        if c in meta:
            d = meta[c][["subject", "age", "healthy", "session"]].join(x[cols], how="inner")
            x = (d.groupby(["subject", "session"])
                 .agg({"age": "first", "healthy": "first", **{m: "mean" for m in cols}}).reset_index())
            x["subject"] = c + ":" + x["subject"].astype(str)
            x["cohort"] = c
        out.append(x)
    return pd.concat(out, ignore_index=True)


def sets(t: pd.DataFrame, e: pd.DataFrame):
    """The rows of Tables 4, 20 and 32: source x report status, then each external cohort."""
    s = []
    for fam, name in (("temple", "Temple"), ("harvard", "Harvard")):
        f = t[t.family == fam]
        s.append((f"{name}, all", f))
        for lab, ln in (("normal", "normal report"), ("abnormal", "abnormal report"), ("unlabelled", "no report")):
            if (f.label == lab).any():
                s.append((f"{name}, {ln}", f[f.label == lab]))
    s.append(("Test, all", t))
    for c in FOUR:
        x = e[e.cohort == c]
        s.append((fc.NAME[c], x))
        if c == "tdbrain":
            h = x.healthy.astype(bool)
            s += [("TDBRAIN, healthy controls", x[h]), ("TDBRAIN, patients", x[~h])]
    return s


def band_sets(t: pd.DataFrame, e4: pd.DataFrame):
    """The rows of Tables 21 and 33: age groups of the test split and of the four pooled cohorts."""
    out = []
    for name, x in (("Temple + Harvard", t), ("TDBRAIN, LEMON, Dortmund, SRM", e4)):
        for lo, hi, lab in fc.BANDS:
            out.append((f"{name}|{lab}", x[(x.age >= lo) & (x.age < hi)]))
        out.append((f"{name}|all", x))
    return out


def r2(s: pd.DataFrame, m: str) -> float:
    return 1 - ((s[m] - s.age) ** 2).sum() / ((s.age - s.age.mean()) ** 2).sum()


def compute(out: str) -> None:
    test, _ = fc.test_split()                   # adults
    ext = fc.external()
    ext = ext[ext.cohort != "chbp"]             # not a report cohort
    oof = fc.cv_validation()
    meta = {c: load_meta(os.path.join(fc.EXT_ROOT, fc.EXTERNAL[c], "cohorts", f"{c}_v1"))
            for c in ("tdbrain", "dortmund")}
    e = sessions(ext, M + OLD + [fc.P4F, fc.CB], meta)
    s = sets(test, e)
    a = fc.compare(s, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)        # Table 22
    for n, x in s:
        for m in M:
            a.loc[n, f"R2 {m}"] = r2(x, m)
    a.to_csv(os.path.join(out, "A.csv"))
    rows = []                                   # how much the errors of P4F and REVE agree (Section 5.5)
    for name, x in (("test, all", test), ("test, Harvard", test[test["family"] == "harvard"]),
                    ("test, Temple", test[test["family"] == "temple"]), ("external, per file", ext)):
        for kind, ma, mb in (("ensembles", fc.P4FENS, fc.REVEENS), ("fold-0 models", fc.P4F, fc.RV)):
            ga, gb = x[ma] - x["age"], x[mb] - x["age"]
            rows.append({"set": name, "models": kind, "n": len(x), "r_gap": np.corrcoef(ga, gb)[0, 1],
                         "r_abs_error": np.corrcoef(ga.abs(), gb.abs())[0, 1],
                         "reve_smaller_pct": 100 * np.mean(gb.abs() < ga.abs())})
    pd.DataFrame(rows).to_csv(os.path.join(out, "agreement.csv"), index=False)
    summary(s, FIGURE).to_csv(os.path.join(out, "main.csv"))                  # Tables 4 and 2
    binned(test, e, FIGURE).to_csv(os.path.join(out, "binned.csv"), index=False)
    p = pathology(oof)                                                          # Table 27, Figure 16
    p[p.n >= 10].to_csv(os.path.join(out, "pathology_p4f.csv"), index=False)   # small cells not written
    fc.compare(s, [fc.P4F, fc.CB], deltas=[fc.CB], ref=fc.P4F).to_csv(os.path.join(out, "D.csv"))
    bs = band_sets(test, e[e.cohort.isin(FOUR)])
    features(s, bs).to_csv(os.path.join(out, "F.csv"))                        # what the features add
    b = fc.compare(bs, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)       # Table 23
    for n, x in bs:
        for m in M:
            b.loc[n, f"bias {m}"] = (x[m] - x.age).mean()
    b.to_csv(os.path.join(out, "B.csv"))
    corr = fc.report_corrections(test, ext, M + OLD, oof)                     # Tables 32, 33
    rows, feat, young = {}, [], []
    for k, (t, x) in corr.items():
        ek = sessions(x, M + OLD, meta)
        feat.append(features(sets(t, ek), band_sets(t, ek[ek.cohort.isin(FOUR)])).assign(correction=k))
        if k in ("none", "lin-all"):
            by_cohort = [(f"{fc.NAME[c]}|{lab}", y) for c in FOUR for lab, y in
                         [(n.split("|")[1], z) for n, z in band_sets(t, ek[ek.cohort == c]) if n.startswith("TDBRAIN")]]
            young.append(features([], by_cohort).assign(correction=k))
        c = fc.compare(sets(t, ek), M)
        for m in M:
            rows[(k, m)] = c[m]
        bb = band_sets(t, ek[ek.cohort.isin(FOUR)])
        cb = fc.compare(bb, M)
        for m in M:
            cb[f"bias {m}"] = [(y[m] - y.age).mean() for _, y in bb]
        cb.to_csv(os.path.join(out, f"Cband_{k}.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "C.csv"))
    pd.concat(feat).to_csv(os.path.join(out, "Fcorr.csv"))
    pd.concat(young).to_csv(os.path.join(out, "Fyoung.csv"))


PATH_MODELS = [fc.P4F, fc.RV, fc.PAIRF]         # fold models out of fold; Table 27 shows P4F


def pathology(oof: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold gap after quad-ref (fm_compare Eqs. (6.4)-(6.6)) per source, group and age group, for the
    P4F and REVE fold models and their mean; groups as in ``docs/fm_encoder_summary.md`` Tables 6.3 / 6.4."""
    fc._scripts()
    from pathology_brain_age import LABEL
    x = oof[oof["age"] >= 18]
    ref = fc.reference_corrected(x, PATH_MODELS)
    fit = fc.reference_fit_set(x)
    out = []
    for fam in ("harvard", "temple"):
        y = ref[ref["family"] == fam]
        g = [("healthy reference", y["reference"] == 1), ("no report", y["label"] == "unlabelled"),
             ("normal report", y["label"] == "normal"), ("abnormal report", y["label"] == "abnormal"),
             ("fit set", fit.loc[y.index])]
        g += [(LABEL[c], y[c] == 1) for c in LABEL if c in y and y.loc[y[c] == 1, "subject"].nunique() >= 30]
        out.append(fc.group_band_gap(y, g, PATH_MODELS).assign(source=fam))
    return pd.concat(out, ignore_index=True)


def pathology_figure(out: str, path: str) -> None:
    """Figure 16: mean out-of-fold gap after quad-ref per age group of selected Harvard groups, P4F fold
    models, with the healthy reference group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.read_csv(os.path.join(out, "pathology_p4f.csv"))
    t = t[(t.source == "harvard") & (t.band != "all ages") & t[fc.P4F].notna()]
    names = ["abnormal report", "dementia", "stroke", "movement disorders", "sleep disorders", "CNS tumours",
             "depression", "multiple sclerosis"]
    ref = t[t.group == "healthy reference"]
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 10.2), sharex=True, sharey=True)
    for k, (ax, g) in enumerate(zip(axes.flat, names)):
        d = t[t.group == g]
        n = int(pd.read_csv(os.path.join(out, "pathology_p4f.csv")).query("source == 'harvard' and band == 'all ages' "
                                                                          "and group == @g")["n"].iloc[0])
        ax.axhline(0, color="#8c8c8c", lw=1)
        ax.fill_between(ref.age, ref[fc.P4F] - 1.96 * ref[fc.P4F + " se"], ref[fc.P4F] + 1.96 * ref[fc.P4F + " se"],
                        color="#4d4d4d", alpha=0.13, lw=0)
        ax.plot(ref.age, ref[fc.P4F], color="#4d4d4d", lw=1.4, ls=(0, (4, 2)), label="healthy reference")
        ax.errorbar(d.age, d[fc.P4F], yerr=1.96 * d[fc.P4F + " se"], color=fc.COLOR[fc.P4F], marker="o", ms=5, lw=1.8,
                    capsize=2.5, label="group, P4F fold models")
        ax.set_title(f"({chr(97 + k)}) {g} ({n:,})", fontsize=11)
        ax.set_xlim(15, 92)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("real age (years)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean gap after quad-ref (y)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def summary(s, models) -> pd.DataFrame:
    """Per set and model: MAE with its 95 % interval over people, R^2, mean gap and Pearson r, next to
    the set's size, mean age and the MAE of predicting its mean age."""
    rows = []
    for name, x in s:
        row = {"set": name, "n": len(x), "people": x.subject.nunique(), "age_mean": x.age.mean(),
               "age_sd": x.age.std(), "mae_predict_mean": (x.age - x.age.mean()).abs().mean()}
        for m in models:
            err = x[m] - x.age
            row[f"MAE {m}"], row[f"MAE {m} lo"], row[f"MAE {m} hi"] = fc.paired_delta(err, np.zeros(len(x)), x.subject)
            row[f"R2 {m}"], row[f"gap {m}"], row[f"r {m}"] = r2(x, m), err.mean(), np.corrcoef(x[m], x.age)[0, 1]
        rows.append(row)
    return pd.DataFrame(rows).set_index("set")


def binned(test: pd.DataFrame, e: pd.DataFrame, models, width: float = 5.0) -> pd.DataFrame:
    """Mean and standard deviation of each model's prediction per age bin of every report cohort
    (``width`` years, ``BIN_WIDTH`` for the small test sets; bins start at 20, the first also holds
    the ages 18-19). A bin needs ``fc.MIN_N`` units of ``fc.MIN_SUBJECTS`` people; ``OPEN_MIN_N``
    units for the open cohorts, which may be shown recording by recording."""
    cohorts = [("temple", test[test.family == "temple"]), ("harvard", test[test.family == "harvard"])]
    cohorts += [(c, e[e.cohort == c]) for c in FOUR]
    rows = []
    for c, x in cohorts:
        need, w = (OPEN_MIN_N if c in fc.OPEN else fc.MIN_N), BIN_WIDTH.get(c, width)
        for lo in np.arange(20.0, 95.0, w):
            b = x[(x.age >= (18.0 if lo == 20.0 else lo)) & (x.age < lo + w)]
            if len(b) < need or b.subject.nunique() < fc.MIN_SUBJECTS:
                continue
            for m in models:
                rows.append({"cohort": c, "bin": lo, "width": w, "n": len(b), "age": b.age.mean(), "model": m,
                             "pred": b[m].mean(), "sd": b[m].std()})
    return pd.DataFrame(rows)


def features(s, bs) -> pd.DataFrame:
    """What the window features add on each set of ``s`` and age group of ``bs``: MAE and mean gap
    of the ensembles with and without them, and the paired change of the MAE (P4F against P4,
    P4F + REVE against P4 + REVE) with its 95 % interval over people."""
    rows = []
    for name, x in list(s) + list(bs):
        row = {"set": name, "n": len(x), "people": x.subject.nunique()}
        if len(x) < fc.MIN_N or row["people"] < fc.MIN_SUBJECTS:
            continue                                        # small cells are not written at all
        for new, old in FEATURE_PAIRS:
            for m in (old, new):
                row[f"MAE {m}"], row[f"gap {m}"] = (x[m] - x.age).abs().mean(), (x[m] - x.age).mean()
            row[f"Δ {new}"], row[f"Δ {new} lo"], row[f"Δ {new} hi"] = fc.paired_delta(
                x[new] - x.age, x[old] - x.age, x.subject)
        rows.append(row)
    return pd.DataFrame(rows).set_index("set")


def minus(s: str) -> str:
    return s.replace("-", "−")


def signed(v: float, d: int = 2) -> str:
    return minus(f"{v:+.{d}f}")


def delta(df: pd.DataFrame, m: str, r: str) -> str:
    return minus(f"{df.loc[r, 'Δ ' + m]:+.2f} [{df.loc[r, 'Δ ' + m + ' lo']:+.2f}, "
                 f"{df.loc[r, 'Δ ' + m + ' hi']:+.2f}]")


def bold(vals):
    lo = round(min(vals), 2)
    return [f"**{v:.2f}**" if round(v, 2) == lo else f"{v:.2f}" for v in vals]


def best_published() -> dict:
    """Per row of Table 3: (study, citation key, protocol, MAE) of the lowest published MAE from a
    paper with a method description."""
    best = {}
    for row, study, key, protocol, mae, kind, _ in PUBLISHED:
        if kind != "abstract" and (row not in best or mae < best[row][3]):
            best[row] = (study, key, protocol, mae)
    return best


def markdown(out: str) -> str:
    p4, rv, bo = M
    a = pd.read_csv(os.path.join(out, "A.csv"), index_col=0)
    b = pd.read_csv(os.path.join(out, "B.csv"), index_col=0)
    c = pd.read_csv(os.path.join(out, "C.csv"), header=[0, 1], index_col=0)
    main = pd.read_csv(os.path.join(out, "main.csv"), index_col=0)
    f = pd.read_csv(os.path.join(out, "F.csv"), index_col=0)
    best = best_published()
    pf = fc.P4FENS
    lines = ["Table 3", "",
             "| cohort | subset | n | P4 ens. | P4F ens., MAE [95 % interval] | P4F ens., $R^2$ | P4F minus P4 [95 % interval] |",
             "|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([main.loc[r, f"MAE {m}"] for m in FINAL])
        lines.append(f"| {coh} | {sub} | {int(main.loc[r, 'n']):,} | {bv[0]} ({minus(format(main.loc[r, 'R2 ' + fc.P4ENS], '.2f'))}) "
                     f"| {bv[1]} [{main.loc[r, f'MAE {pf} lo']:.2f}, {main.loc[r, f'MAE {pf} hi']:.2f}] "
                     f"| {minus(format(main.loc[r, 'R2 ' + pf], '.2f'))} | {delta(f, pf, r)} |")
    lines += ["", "Table 2", "",
              "| cohort | ours is | best published MAE | study and its protocol | ours, MAE [95 % interval] "
              "| ours, $R^2$ | ours minus published |",
              "|---|---|---|---|---|---|---|"]
    for r, name, setting in SOTA_ROWS:
        ours = (f"{main.loc[r, 'MAE ' + pf]:.2f} [{main.loc[r, 'MAE ' + pf + ' lo']:.2f}, "
                f"{main.loc[r, 'MAE ' + pf + ' hi']:.2f}]")
        fit = minus(format(main.loc[r, "R2 " + pf], ".2f"))
        if r in best:
            study, key, protocol, mae = best[r]
            lines.append(f"| {name} | {setting} | {mae:.2f} | {study} [@{key}]: {protocol} | {ours} | {fit} | "
                         f"{signed(main.loc[r, 'MAE ' + pf] - mae)} |")
        else:
            lines.append(f"| {name} | {setting} | – | none found | {ours} | {fit} | – |")
    lines += ["", "Table 22", "",
             "| cohort | subset | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
             "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([a.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({minus(format(a.loc[r, 'R2 ' + m], '.2f'))})" for i, m in enumerate(M)]
        lines.append(f"| {coh} | {sub} | {int(a.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(a, rv, r)} | {delta(a, bo, r)} |")
    lines += ["", "Table 23", "",
              "| set | age | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
              "|---|---|---|---|---|---|---|---|"]
    for r in b.index:
        s, age = r.split("|")
        bv = bold([b.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({signed(b.loc[r, 'bias ' + m], 1)})" for i, m in enumerate(M)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(b.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(b, rv, r)} | {delta(b, bo, r)} |")
    lines += ["", "Table 34", "",
              "| cohort | subset | none | lin-all | quad-norm | quad-norm-H | quad-ref |",
              "|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        v = [c.loc[r, (k, pf)] for k in CORRECTIONS]
        lines.append(f"| {coh} | {sub} | {v[0]:.2f} | " + " | ".join(bold(v[1:])) + " |")
    cb = {k: pd.read_csv(os.path.join(out, f"Cband_{k}.csv"), index_col=0) for k in CORRECTIONS}
    lines += ["", "Table 35", "",
              "| set | age | n | none | lin-all | quad-norm | quad-norm-H | quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for r in cb["none"].index:
        s, age = r.split("|")
        bv = bold([cb[k].loc[r, pf] for k in CORRECTIONS])
        cells = [f"{bv[i]} ({signed(cb[k].loc[r, 'bias ' + pf], 1)})" for i, k in enumerate(CORRECTIONS)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(cb['none'].loc[r, 'n']):,} | "
                     + " | ".join(cells) + " |")
    # Table 27: P4F fold models out of fold; n, mean age, all ages with its half-width, age groups as the mean gap
    pt = pd.read_csv(os.path.join(out, "pathology_p4f.csv"))
    lines += ["", "Table 27", "",
              "| source | group | n | age | all ages | 18–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70+ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for src, groups in PATHOLOGY.items():
        y = pt[pt.source == src.lower()]
        for i, g in enumerate(groups):
            z = y[y.group == g].set_index("band")
            allr = z.loc["all ages"]

            def cell(b, half=False):
                if b not in z.index or pd.isna(z.loc[b, fc.P4F]):
                    return "–"
                v, se = z.loc[b, fc.P4F], z.loc[b, fc.P4F + " se"]
                txt = minus(f"{v:+.1f}") + (f" ± {1.96 * se:.1f}" if half else "")
                return f"**{txt}**" if v - 1.96 * se > 0 else txt
            lines.append(f"| {src if i == 0 else ''} | {g} | {int(allr['n']):,} | {allr['age']:.0f} | {cell('all ages', True)} | "
                         + " | ".join(cell(lab) for _, _, lab in fc.BANDS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/data/external_eval/tech_report/fm_encoders")
    ap.add_argument("--tables-only", action="store_true", help="re-format saved CSVs without recomputing")
    ap.add_argument("--fig-dir", default="docs/tech_report", help="Figure 16 (fig_pathology_bands.png)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.tables_only:
        compute(args.out)
    pathology_figure(args.out, os.path.join(args.fig_dir, "fig_pathology_bands.png"))
    md = markdown(args.out)
    with open(os.path.join(args.out, "tables.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()

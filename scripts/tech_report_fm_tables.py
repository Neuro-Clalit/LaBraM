"""Tables 14, 34-38 and 39 of the technical report: the final models (LaBraM with window features,
REVE and their mean) per cohort, and the encoder comparison of Section 6.8.

The encoder comparison of ``docs/fm_encoder_summary.md`` (``labram/eval/fm_compare.py``)
re-scored in the technical report's protocol: adults only, the first 5 minutes in-domain,
every window externally, TDBRAIN and Dortmund as sessions (mean of a session's files, the
units of Table 15). The LaBraM ensemble is P4F, the five P4 fold models with handcrafted
window features (``fm_compare.REPORT``). Writes the intermediate CSVs and ``tables.md`` (the
Markdown rows that go into ``docs/tech_report/brain_age_tech_report.src.md``) to ``--out``:

* Table 14 -- the P4, P4F, REVE and P4F + REVE ensembles by cohort and subset, MAE (R^2), with
  the best published MAE (``main.csv``: MAE with its 95 % interval over people, R^2, mean gap, r;
  ``binned.csv``: mean prediction per 5-year age bin and cohort, the data of the report's
  predicted-against-true-age figure). ``scripts/tech_report_final_figures.py`` draws from both;
* Table 34 -- the P4F, REVE and P4F + REVE ensembles by cohort and subset, MAE (R^2) and
  the paired-bootstrap Delta against the P4F ensemble (``A.csv``; CBraMod against P4F
  fold 0 in ``D.csv``, quoted in the text);
* Table 35 -- the same by age group, MAE (mean gap) (``B.csv``);
* Table 36 -- mean absolute corrected gap after quad-norm per ensemble and for the
  P4F + REVE ensemble after lin-all / quad-norm-H / quad-ref (``C.csv``);
* Table 37 -- the P4F + REVE ensemble by age group under each correction (``Cband_*.csv``);
* Table 38 -- selected groups of the out-of-fold pathology tables
  ``docs/data/fm_encoders/tables/table_6_{3,4}.md`` (``fm_compare.group_band_gap``);
* Table 39 -- the best model against the best published MAE per cohort (``PUBLISHED``, ``main.csv``).

Quoted in the text: what the features add, the P4F ensemble against the P4 ensemble of
Table 15 and P4F + REVE against P4 + REVE, per set (``F.csv``) and per age group
(``Fband.csv``), and after each correction (``Fcorr.csv``; the age groups of each healthy
external cohort before and after lin-all in ``Fyoung.csv``).

Usage::

    PYTHONPATH=$PWD .venv/bin/python scripts/tech_report_fm_tables.py \
        --out docs/data/external_eval/tech_report/fm_encoders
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
FINAL = [fc.P4ENS, fc.P4FENS, fc.REVEENS, fc.BOTHF]   # Table 14: the attention ensemble and what was added to it
SHORT = {fc.P4ENS: "P4 ens.", fc.P4FENS: "P4F ens.", fc.REVEENS: "REVE ens.", fc.BOTHF: "P4F + REVE ens."}
OPEN_MIN_N = 10                                 # age bins of the open cohorts (no data use agreement) in binned.csv
BIN_WIDTH = {"temple": 10.0, "srm": 10.0}       # years; 5 elsewhere (the small test sets need wider bins)
# Published EEG brain-age results per row of Table 14: (row, study, citation key, protocol, MAE, kind, R^2 or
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
    ("CHBP", "Engemann et al.", "engemann2022benchmark", "10-fold cross-validation inside CHBP, i.e. out-of-fold "
     "predictions of models trained on the other 90 % of CHBP (Table 40)", 6.48, "within", 0.18),
]
# Shorter protocol text for Table 14's narrow "best published" column (Table 39 gives the full one).
TABLE14_PROTOCOL = {"LEMON": "trained on LEMON, out of fold", "CHBP": "trained on CHBP, out of fold"}
SOTA_ROWS = [("Temple, normal report", "Temple, normal report", "in-domain"),
             ("Temple, abnormal report", "Temple, abnormal report", "in-domain"),
             ("Harvard, all", "Harvard", "in-domain"), ("TDBRAIN", "TDBRAIN", "zero-shot"),
             ("LEMON", "LEMON", "zero-shot"), ("Dortmund", "Dortmund", "zero-shot"), ("SRM", "SRM", "zero-shot"),
             ("CHBP", "CHBP", "zero-shot")]
FEATURE_PAIRS = [(fc.P4FENS, fc.P4ENS), (fc.BOTHF, fc.BOTH)]
FOUR = ["tdbrain", "lemon", "dortmund", "srm"]  # the external cohorts pooled in Table 25
CORRECTIONS = ["none", "lin-all", "quad-norm", "quad-norm-H", "quad-ref"]
ROWS = [("Temple, in-domain", "all", "Temple, all"), ("", "normal report", "Temple, normal report"),
        ("", "abnormal report", "Temple, abnormal report"),
        ("Harvard, in-domain", "all", "Harvard, all"), ("", "normal report", "Harvard, normal report"),
        ("", "abnormal report", "Harvard, abnormal report"), ("", "no report", "Harvard, no report"),
        ("Temple + Harvard", "all", "Test, all"),
        ("TDBRAIN, zero-shot (sessions)", "all", "TDBRAIN"), ("", "healthy controls", "TDBRAIN, healthy controls"),
        ("", "patients", "TDBRAIN, patients"),
        ("LEMON, zero-shot", "all, healthy", "LEMON"), ("Dortmund, zero-shot (sessions)", "all, healthy", "Dortmund"),
        ("SRM, zero-shot", "all, healthy", "SRM"), ("CHBP, zero-shot", "all, healthy", "CHBP")]
PATHOLOGY = {"Harvard": ("table_6_3.md", ["healthy reference", "normal report", "abnormal report", "epilepsy",
                                          "depression", "movement disorders", "stroke", "dementia"]),
             "Temple": ("table_6_4.md", ["healthy reference", "abnormal report", "epilepsy",
                                         "traumatic brain injury", "substance use", "stroke"])}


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
    """The rows of Tables 14, 34 and 36: source x report status, then each external cohort."""
    s = []
    for fam, name in (("temple", "Temple"), ("harvard", "Harvard")):
        f = t[t.family == fam]
        s.append((f"{name}, all", f))
        for lab, ln in (("normal", "normal report"), ("abnormal", "abnormal report"), ("unlabelled", "no report")):
            if (f.label == lab).any():
                s.append((f"{name}, {ln}", f[f.label == lab]))
    s.append(("Test, all", t))
    for c in ("tdbrain", "lemon", "dortmund", "srm", "chbp"):
        x = e[e.cohort == c]
        s.append((fc.NAME[c], x))
        if c == "tdbrain":
            h = x.healthy.astype(bool)
            s += [("TDBRAIN, healthy controls", x[h]), ("TDBRAIN, patients", x[~h])]
    return s


def band_sets(t: pd.DataFrame, e4: pd.DataFrame):
    """The rows of Tables 35 and 37: age groups of the test split and of the four pooled cohorts."""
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
    oof = fc.cv_validation()
    meta = {c: load_meta(os.path.join(fc.EXT_ROOT, fc.EXTERNAL[c], "cohorts", f"{c}_v1"))
            for c in ("tdbrain", "dortmund")}
    e = sessions(ext, M + OLD + [fc.P4F, fc.CB], meta)
    s = sets(test, e)
    a = fc.compare(s, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)        # Table 34
    for n, x in s:
        for m in M:
            a.loc[n, f"R2 {m}"] = r2(x, m)
    a.to_csv(os.path.join(out, "A.csv"))
    summary(s, FINAL).to_csv(os.path.join(out, "main.csv"))                   # Tables 14 and 39
    binned(test, e, FINAL).to_csv(os.path.join(out, "binned.csv"), index=False)
    fc.compare(s, [fc.P4F, fc.CB], deltas=[fc.CB], ref=fc.P4F).to_csv(os.path.join(out, "D.csv"))
    bs = band_sets(test, e[e.cohort.isin(FOUR)])
    features(s, bs).to_csv(os.path.join(out, "F.csv"))                        # what the features add
    b = fc.compare(bs, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)       # Table 35
    for n, x in bs:
        for m in M:
            b.loc[n, f"bias {m}"] = (x[m] - x.age).mean()
    b.to_csv(os.path.join(out, "B.csv"))
    corr = fc.report_corrections(test, ext, M + OLD, oof)                     # Tables 36, 37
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
    cohorts += [(c, e[e.cohort == c]) for c in ("tdbrain", "lemon", "dortmund", "srm", "chbp")]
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
    """Per row of Table 14: (study, citation key, protocol, MAE) of the lowest published MAE from a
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
    best = best_published()
    lines = ["Table 14", "",
             "| cohort | subset | n | " + " | ".join(SHORT[m] for m in FINAL) + " | best published |",
             "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([main.loc[r, f"MAE {m}"] for m in FINAL])
        cells = [f"{bv[i]} ({minus(format(main.loc[r, 'R2 ' + m], '.2f'))})" for i, m in enumerate(FINAL)]
        pub = (f"{best[r][3]:.2f}, {TABLE14_PROTOCOL.get(r, best[r][2])} [@{best[r][1]}]"
               if r in best else "")
        lines.append(f"| {coh} | {sub} | {int(main.loc[r, 'n']):,} | " + " | ".join(cells) + f" | {pub} |")
    lines += ["", "Table 39", "",
              "| cohort | ours is | best published MAE | study and its protocol | ours, MAE [95 % interval] "
              "| ours, $R^2$ | ours minus published |",
              "|---|---|---|---|---|---|---|"]
    for r, name, setting in SOTA_ROWS:
        ours = (f"{main.loc[r, 'MAE ' + bo]:.2f} [{main.loc[r, 'MAE ' + bo + ' lo']:.2f}, "
                f"{main.loc[r, 'MAE ' + bo + ' hi']:.2f}]")
        fit = minus(format(main.loc[r, "R2 " + bo], ".2f"))
        if r in best:
            study, key, protocol, mae = best[r]
            lines.append(f"| {name} | {setting} | {mae:.2f} | {study} [@{key}]: {protocol} | {ours} | {fit} | "
                         f"{signed(main.loc[r, 'MAE ' + bo] - mae)} |")
        else:
            lines.append(f"| {name} | {setting} | – | none found | {ours} | {fit} | – |")
    lines += ["", "Table 34", "",
             "| cohort | subset | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
             "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([a.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({minus(format(a.loc[r, 'R2 ' + m], '.2f'))})" for i, m in enumerate(M)]
        lines.append(f"| {coh} | {sub} | {int(a.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(a, rv, r)} | {delta(a, bo, r)} |")
    lines += ["", "Table 35", "",
              "| set | age | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
              "|---|---|---|---|---|---|---|---|"]
    for r in b.index:
        s, age = r.split("|")
        bv = bold([b.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({signed(b.loc[r, 'bias ' + m], 1)})" for i, m in enumerate(M)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(b.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(b, rv, r)} | {delta(b, bo, r)} |")
    lines += ["", "Table 36", "",
              "| cohort | subset | P4F ens., quad-norm | REVE ens., quad-norm | P4F + REVE ens., quad-norm "
              "| P4F + REVE ens., lin-all | P4F + REVE ens., quad-norm-H | P4F + REVE ens., quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        v = [c.loc[r, ("quad-norm", m)] for m in M] + [c.loc[r, (k, bo)] for k in ("lin-all", "quad-norm-H", "quad-ref")]
        lines.append(f"| {coh} | {sub} | " + " | ".join([f"{x:.2f}" for x in v[:2]] + bold(v[2:])) + " |")
    cb = {k: pd.read_csv(os.path.join(out, f"Cband_{k}.csv"), index_col=0) for k in CORRECTIONS}
    lines += ["", "Table 37", "",
              "| set | age | n | none | lin-all | quad-norm | quad-norm-H | quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for r in cb["none"].index:
        s, age = r.split("|")
        bv = bold([cb[k].loc[r, bo] for k in CORRECTIONS])
        cells = [f"{bv[i]} ({signed(cb[k].loc[r, 'bias ' + bo], 1)})" for i, k in enumerate(CORRECTIONS)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(cb['none'].loc[r, 'n']):,} | "
                     + " | ".join(cells) + " |")
    # Table 38: n, mean age, all ages with its half-width, age groups as the mean gap only
    lines += ["", "Table 38", "",
              "| source | group | n | age | all ages | 18–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70+ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for src, (f, groups) in PATHOLOGY.items():
        rows = [ln for ln in open(os.path.join("docs/data/fm_encoders/tables", f)) if ln.startswith("|")]
        by_group = {r[0]: r for r in ([x.strip() for x in ln.strip("|\n").split("|")] for ln in rows[2:])}
        for i, g in enumerate(groups):
            group, n, _people, age, overall, *bands = by_group[g]

            def mean_only(cell):
                v = cell.strip("*").split(" ±")[0]
                return f"**{v}**" if cell.startswith("**") else v
            lines.append(f"| {src if i == 0 else ''} | {group} | {n} | {age} | {overall} | "
                         + " | ".join(mean_only(x) for x in bands) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/data/external_eval/tech_report/fm_encoders")
    ap.add_argument("--tables-only", action="store_true", help="re-format saved CSVs without recomputing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.tables_only:
        compute(args.out)
    md = markdown(args.out)
    with open(os.path.join(args.out, "tables.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()

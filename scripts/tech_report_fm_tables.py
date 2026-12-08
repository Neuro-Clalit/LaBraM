"""Tables 31-35 of the technical report (Section 6.8: window features, the REVE and CBraMod encoders).

The encoder comparison of ``docs/fm_encoder_summary.md`` (``labram/eval/fm_compare.py``)
re-scored in the technical report's protocol: adults only, the first 5 minutes in-domain,
every window externally, TDBRAIN and Dortmund as sessions (mean of a session's files, the
units of Table 13). The LaBraM ensemble is P4F, the five P4 fold models with handcrafted
window features (``fm_compare.REPORT``). Writes the intermediate CSVs and ``tables.md`` (the
Markdown rows that go into ``docs/tech_report/brain_age_tech_report.src.md``) to ``--out``:

* Table 31 -- the P4F, REVE and P4F + REVE ensembles by cohort and subset, MAE (R^2) and
  the paired-bootstrap Delta against the P4F ensemble (``A.csv``; CBraMod against P4F
  fold 0 in ``D.csv``, quoted in the text);
* Table 32 -- the same by age group, MAE (mean gap) (``B.csv``);
* Table 33 -- mean absolute corrected gap after quad-norm per ensemble and for the
  P4F + REVE ensemble after lin-all / quad-norm-H / quad-ref (``C.csv``);
* Table 34 -- the P4F + REVE ensemble by age group under each correction (``Cband_*.csv``);
* Table 35 -- selected groups of the out-of-fold pathology tables
  ``docs/data/fm_encoders/tables/table_6_{3,4}.md`` (``fm_compare.group_band_gap``).

Quoted in the text: what the features add, the P4F ensemble against the P4 ensemble of
Table 13 and P4F + REVE against P4 + REVE, per set (``F.csv``) and per age group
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

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from external_cohort_table import load_meta  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

M = fc.REPORT                                   # P4Fens, REVEens, P4Fens + REVEens
OLD = [fc.P4ENS, fc.BOTH]                       # the ensembles without the window features
FEATURE_PAIRS = [(fc.P4FENS, fc.P4ENS), (fc.BOTHF, fc.BOTH)]
FOUR = ["tdbrain", "lemon", "dortmund", "srm"]  # the external cohorts pooled in Table 23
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
    """The rows of Tables 31 and 33: source x report status, then each external cohort."""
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
    """The rows of Tables 32 and 34: age groups of the test split and of the four pooled cohorts."""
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
    a = fc.compare(s, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)        # Table 31
    for n, x in s:
        for m in M:
            a.loc[n, f"R2 {m}"] = r2(x, m)
    a.to_csv(os.path.join(out, "A.csv"))
    fc.compare(s, [fc.P4F, fc.CB], deltas=[fc.CB], ref=fc.P4F).to_csv(os.path.join(out, "D.csv"))
    bs = band_sets(test, e[e.cohort.isin(FOUR)])
    features(s, bs).to_csv(os.path.join(out, "F.csv"))                        # what the features add
    b = fc.compare(bs, M, deltas=[fc.REVEENS, fc.BOTHF], ref=fc.P4FENS)       # Table 32
    for n, x in bs:
        for m in M:
            b.loc[n, f"bias {m}"] = (x[m] - x.age).mean()
    b.to_csv(os.path.join(out, "B.csv"))
    corr = fc.report_corrections(test, ext, M + OLD, oof)                     # Tables 33, 34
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


def markdown(out: str) -> str:
    p4, rv, bo = M
    a = pd.read_csv(os.path.join(out, "A.csv"), index_col=0)
    b = pd.read_csv(os.path.join(out, "B.csv"), index_col=0)
    c = pd.read_csv(os.path.join(out, "C.csv"), header=[0, 1], index_col=0)
    lines = ["Table 31", "",
             "| cohort | subset | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
             "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([a.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({minus(format(a.loc[r, 'R2 ' + m], '.2f'))})" for i, m in enumerate(M)]
        lines.append(f"| {coh} | {sub} | {int(a.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(a, rv, r)} | {delta(a, bo, r)} |")
    lines += ["", "Table 32", "",
              "| set | age | n | P4F ens. | REVE ens. | P4F + REVE ens. | Δ REVE ens. | Δ P4F + REVE ens. |",
              "|---|---|---|---|---|---|---|---|"]
    for r in b.index:
        s, age = r.split("|")
        bv = bold([b.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({signed(b.loc[r, 'bias ' + m], 1)})" for i, m in enumerate(M)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(b.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(b, rv, r)} | {delta(b, bo, r)} |")
    lines += ["", "Table 33", "",
              "| cohort | subset | P4F ens., quad-norm | REVE ens., quad-norm | P4F + REVE ens., quad-norm "
              "| P4F + REVE ens., lin-all | P4F + REVE ens., quad-norm-H | P4F + REVE ens., quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        v = [c.loc[r, ("quad-norm", m)] for m in M] + [c.loc[r, (k, bo)] for k in ("lin-all", "quad-norm-H", "quad-ref")]
        lines.append(f"| {coh} | {sub} | " + " | ".join([f"{x:.2f}" for x in v[:2]] + bold(v[2:])) + " |")
    cb = {k: pd.read_csv(os.path.join(out, f"Cband_{k}.csv"), index_col=0) for k in CORRECTIONS}
    lines += ["", "Table 34", "",
              "| set | age | n | none | lin-all | quad-norm | quad-norm-H | quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for r in cb["none"].index:
        s, age = r.split("|")
        bv = bold([cb[k].loc[r, bo] for k in CORRECTIONS])
        cells = [f"{bv[i]} ({signed(cb[k].loc[r, 'bias ' + bo], 1)})" for i, k in enumerate(CORRECTIONS)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(cb['none'].loc[r, 'n']):,} | "
                     + " | ".join(cells) + " |")
    # Table 35: n, mean age, all ages with its half-width, age groups as the mean gap only
    lines += ["", "Table 35", "",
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

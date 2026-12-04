"""Section 6.8 and the final table of Section 7 of the technical report (the REVE and CBraMod
foundation-model encoders, and the P4 + REVE ensemble against published results).

The encoder comparison of ``docs/fm_encoder_summary.md`` (``labram/eval/fm_compare.py``)
re-scored in the technical report's protocol: adults only, the first 5 minutes in-domain,
every window externally, TDBRAIN and Dortmund as sessions (mean of a session's files, the
units of Table 13). The P4 fold models are those of Table 13 (``own_5min_models.json`` and the
external ``*_all_models.json`` of ``/data/runs/heedb/external_eval``), so every P4 number of the
report agrees.

Two steps (``scripts/external_runs/tech_report.sh fm`` runs both, with the cohort table and the
rejection scores of the three ensembles in between):

``prepare``  one evaluation JSON + window folder per report set under ``--report-eval``, holding
             the P4 (``P4_L1_f<k>``) and REVE (``RV5_L1_f<k>``) fold models and three ensembles:
             ``P4ens``, ``REVEens`` and ``P4REVEens`` (the 10 fold models; its prediction is
             (P4ens + REVEens) / 2, report Eq. (37)). The window folders link the saved window
             predictions and attention weights (REVE externally: ``fm_external.sh`` with
             ``WINDOWS=``), so ``external_cohort_table.py`` and ``rejection_scores.py`` score and
             reject the P4 + REVE ensemble exactly as they do the P4 ensemble.
``tables``   (default) the CSVs and ``tables.md`` (the Markdown rows that go into
             ``docs/tech_report/brain_age_tech_report.src.md``) in ``--out``:

* Table 31 -- the P4, REVE and P4 + REVE ensembles by cohort and subset, MAE (R^2) and the
  paired-bootstrap Delta against the P4 ensemble (``A.csv``; CBraMod against P4 fold 0 in
  ``D.csv``, quoted in the text);
* Table 32 -- the same by age group, MAE (mean gap) (``B.csv``);
* Table 33 -- mean absolute corrected gap after quad-norm per ensemble and for the P4 + REVE
  ensemble after lin-all / quad-norm-H / quad-ref (``C.csv``; paired differences in ``C_delta.csv``);
* Table 34 -- the P4 + REVE ensemble by age group under each correction and after rejecting the
  20 % least confident units of each cohort (``Cband_*.csv``, ``band_reject.csv``);
* Table 35 -- every curve x fit set of the age-bias correction for the P4 + REVE ensemble
  (``variants.csv``);
* Table 36 -- MAE of the 80 % most confident units per ensemble and score (``rejection_scores.csv``);
* Table 37 -- selected groups of the out-of-fold pathology tables
  ``docs/data/fm_encoders/tables/table_6_{3,4}.md`` (``fm_compare.group_band_gap``);
* Table 39 -- the P4 + REVE ensemble as predicted, after 20 % rejection and after quad-norm against
  the best published result per cohort (``cohort_table.csv``, ``C.csv``).

Usage::

    PYTHONPATH=$PWD .venv/bin/python scripts/tech_report_fm_tables.py prepare
    PYTHONPATH=$PWD .venv/bin/python scripts/tech_report_fm_tables.py \
        --out docs/data/external_eval/tech_report/fm_encoders
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rejection_scores as rs  # noqa: E402
from external_cohort_table import load_meta  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402

M = fc.MAIN                                     # P4ens, REVEens, P4ens + REVEens
FOUR = ["tdbrain", "lemon", "dortmund", "srm"]  # the external cohorts pooled in Table 23
REPORT = ["temple", "harvard", "tdbrain", "lemon", "dortmund", "srm", "chbp"]
CORRECTIONS = ["none", "lin-all", "quad-norm", "quad-norm-H", "quad-ref"]
P4_EVAL = "/data/runs/heedb/external_eval"                        # Table 13's P4 fold models
REPORT_EVAL = "/data/runs/heedb/fm_encoders/report_eval"           # written by ``prepare``
REVE_WINDOWS = "/data/runs/heedb/fm_encoders/eval_windows/windows"  # fm_external.sh score, WINDOWS=
# report set -> (P4 evaluation JSON, P4 window folder) in P4_EVAL; Temple and Harvard share "own"
P4_SOURCES = {"own": ("own_5min_models.json", "own_5min_models"), "tdbrain": ("tdbrain_all_models.json", "tdbrain_all"),
              "lemon": ("lemon_all_models.json", "lemon_all_models"), "dortmund": ("dortmund_all_models.json", "dortmund_all"),
              "srm": ("srm_all_models.json", "srm_all"), "chbp": ("chbp_all_models.json", "chbp_all_models")}
P4_MEMBERS = [f"P4_L1_f{k}" for k in fc.FOLDS]
REVE_MEMBERS = [f"RV5_L1_f{k}" for k in fc.FOLDS]
ENSEMBLE = {fc.P4ENS: "P4ens", fc.REVEENS: "REVEens", fc.BOTH: "P4REVEens"}   # fm_compare name -> JSON name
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
# Table 39: (row label, cohort, group of cohort_table.csv, row of A.csv, best published MAE or None,
# its protocol and reference) -- the lowest MAE from a paper with a method description (Table 38)
PUBLISHED = [("Temple, normal report", "temple", "healthy", "Temple, normal report", 6.60,
              "within [@gemein2024revisited]"),
             ("Temple, abnormal report", "temple", "pathological", "Temple, abnormal report", 12.85,
              "within [@gemein2024revisited]"),
             ("Harvard, all", "harvard", "all", "Harvard, all", None, "none found"),
             ("TDBRAIN, all (sessions)", "tdbrain", "all", "TDBRAIN", 4.95, "not stated [@hu2025neoba]"),
             ("LEMON", "lemon", "all", "LEMON", 7.75, "within [@engemann2022benchmark]"),
             ("Dortmund (sessions)", "dortmund", "all", "Dortmund", 7.69, "zero-shot [@hajhassani2026artifact]"),
             ("SRM", "srm", "all", "SRM", None, "none found"),
             ("CHBP", "chbp", "all", "CHBP", 6.48, "within [@engemann2022benchmark]")]
NB = "\u00a0"      # joins a value and its bracket, so md_to_pdf keeps them on one line


# ------------------------------------------------------------------ prepare
def _link(src: str, dst: str) -> None:
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def _reve_member(name: str, k: int):
    """(predictions, window parquet) of REVE fold model k on a report set: the test split from the
    training run's saved windows (first 5 minutes, best epoch), an external cohort from the scores
    of ``fm_external.sh`` (predictions as in Section 6.8) and its windows saved with ``WINDOWS=``."""
    run, epoch, tag = fc.REVE_CV[k]
    m = f"RV5_L1_f{k}"
    if name == "own":
        path = os.path.join(run, "analysis", f"test_bag_weights_epoch{epoch:02d}.parquet")
        return fc.bag_predictions(path), path
    pred = fc._json_predictions(os.path.join(fc.EVAL, f"{name}_all_{tag}.json"), m)[m]
    return pred, os.path.join(REVE_WINDOWS, f"{name}_all", f"{m}_test.parquet")


def prepare(root: str) -> None:
    for name, (p4_json, p4_win) in P4_SOURCES.items():
        res = json.load(open(os.path.join(P4_EVAL, p4_json)))
        wdir = os.path.join(root, "windows", name)
        os.makedirs(wdir, exist_ok=True)
        pred = {}
        for m in P4_MEMBERS:
            pred[m] = pd.Series(res[m]["splits"]["test"]["predictions"], dtype=float)
            _link(os.path.join(P4_EVAL, "windows", p4_win, f"{m}_test.parquet"), os.path.join(wdir, f"{m}_test.parquet"))
        for k, m in zip(fc.FOLDS, REVE_MEMBERS):
            pred[m], path = _reve_member(name, k)
            _link(path, os.path.join(wdir, f"{m}_test.parquet"))
        idx = pred[P4_MEMBERS[0]].index
        if any(set(p.index) != set(idx) for p in pred.values()):
            raise ValueError(f"{name}: the fold models scored different recordings")
        p4 = pd.Series(res["P4ens"]["splits"]["test"]["predictions"], dtype=float).reindex(idx)
        if float((p4 - pd.DataFrame({m: pred[m] for m in P4_MEMBERS}).mean(axis=1).reindex(idx)).abs().max()) > 1e-6:
            raise ValueError(f"{name}: P4ens is not the mean of its fold models")
        reve = pd.DataFrame({m: pred[m].reindex(idx) for m in REVE_MEMBERS}).mean(axis=1)
        out = {m: {"splits": {"test": {"predictions": p.reindex(idx).to_dict()}}} for m, p in pred.items()}
        for ens, members, p in (("P4ens", P4_MEMBERS, p4), ("REVEens", REVE_MEMBERS, reve),
                                ("P4REVEens", P4_MEMBERS + REVE_MEMBERS, (p4 + reve) / 2)):
            out[ens] = {"members": members, "splits": {"test": {"predictions": p.to_dict()}}}
        with open(os.path.join(root, f"{name}_models.json"), "w") as fh:
            json.dump(out, fh)
        print(f"{name}: {len(idx):,} recordings, windows in {wdir}")


def set_spec(name: str):
    """(cohort dir, evaluation JSON, window folder, family) of a report set after ``prepare``."""
    if name in ("temple", "harvard"):
        return fc.COHORT, os.path.join(REPORT_EVAL, "own_models.json"), os.path.join(REPORT_EVAL, "windows", "own"), name
    return (os.path.join(fc.EXT_ROOT, fc.EXTERNAL[name], "cohorts", f"{name}_v1"),
            os.path.join(REPORT_EVAL, f"{name}_models.json"), os.path.join(REPORT_EVAL, "windows", name), None)


# ------------------------------------------------------------------ units and sets
def sessions(e: pd.DataFrame, cols, meta) -> pd.DataFrame:
    """One row per scoring unit with a ``unit`` key: TDBRAIN and Dortmund sessions (the mean of a
    session's files' predictions, key '<subject>|<session>'), every other recording (key = stem)."""
    out = []
    for c, x in e.groupby("cohort", sort=False):
        if c in meta:
            d = meta[c][["subject", "age", "healthy", "session"]].join(x[cols], how="inner")
            x = (d.groupby(["subject", "session"])
                 .agg({"age": "first", "healthy": "first", **{m: "mean" for m in cols}}).reset_index())
            x["unit"] = x["subject"].astype(str) + "|" + x["session"].astype(str)
            x["subject"] = c + ":" + x["subject"].astype(str)
            x["cohort"] = c
        else:
            x = x.assign(unit=x.index, healthy=True)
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


def table13_p4(test: pd.DataFrame) -> pd.DataFrame:
    """The test split with the P4 fold models of Table 13 (``own_5min_models.json``) instead of
    the training-run predictions of ``fm_compare.test_split`` (fold 3 there is epoch 15)."""
    res = json.load(open(os.path.join(REPORT_EVAL, "own_models.json")))
    x = test.copy()
    for k, m in zip(fc.FOLDS, P4_MEMBERS):
        x[f"P4 f{k}"] = pd.Series(res[m]["splits"]["test"]["predictions"], dtype=float).reindex(x.index)
    if x[[f"P4 f{k}" for k in fc.FOLDS]].isna().any().any():
        raise ValueError("a P4 fold model lacks a test recording")
    x[fc.P4ENS] = x[[f"P4 f{k}" for k in fc.FOLDS]].mean(axis=1)
    x[fc.BOTH] = (x[fc.P4ENS] + x[fc.REVEENS]) / 2
    return x


def own_corrected(u: pd.DataFrame, fit_mask, degree: int, folds=5, seed=0) -> pd.DataFrame:
    """The cohort's own curve (lin-own / quad-own): each unit's prediction minus the polynomial of the
    gap on the real age fitted on the cohort's healthy units (``fit_mask``), cross-fitted by person:
    the people are dealt into ``folds`` parts and each part is corrected with the curve of the others."""
    people = u["subject"].unique()
    part = pd.Series(np.random.default_rng(seed).permutation(len(people)) % folds, index=people)
    k = part.reindex(u["subject"]).to_numpy()
    out = u.copy()
    for j in range(folds):
        out.loc[k == j, M] = fc.bias_corrected(u[k == j], u[(k != j) & fit_mask], M, degree)[M]
    return out


def variant_frames(test, ext, oof, meta):
    """Every age-bias correction of Table 35 as (curve, fit set, test units, external units)."""
    harvard = oof[oof["family"] == "harvard"]
    norm = ("normal",)
    fits = [("none", "–", test, ext),
            ("line", "all test recordings (lin-all)", fc.corrected(test, M), fc.corrected(ext, M, fit=test)),
            ("quadratic", "all test recordings", fc.corrected(test, M, degree=2), fc.corrected(ext, M, fit=test, degree=2)),
            ("quadratic", "normal-report test recordings", fc.corrected(test, M, degree=2, status=norm),
             fc.corrected(ext, M, fit=test, degree=2, status=norm)),
            ("line", "out-of-fold normal reports", fc.gemein(test, M, oof, degree=1), fc.gemein(ext, M, oof, degree=1)),
            ("quadratic", "all out-of-fold recordings", fc.gemein(test, M, oof, status=None),
             fc.gemein(ext, M, oof, status=None)),
            ("quadratic", "out-of-fold normal reports (quad-norm)", fc.gemein(test, M, oof), fc.gemein(ext, M, oof)),
            ("quadratic", "out-of-fold Harvard normal reports (quad-norm-H)", fc.gemein(test, M, harvard),
             fc.gemein(ext, M, harvard)),
            ("quadratic", "out-of-fold reference, no report, headache (quad-ref)", fc.reference_from_oof(test, M, oof),
             fc.reference_from_oof(ext, M, oof, by=None))]
    out = [(curve, fit, t, sessions(e, M, meta)) for curve, fit, t, e in fits]
    e = sessions(ext, M, meta)
    for curve, degree in (("line", 1), ("quadratic", 2)):
        t = pd.concat([own_corrected(x, (x.label == "normal").to_numpy(), degree)
                       for x in (test[test.family == f] for f in ("temple", "harvard"))]).reindex(test.index)
        x = pd.concat([own_corrected(u, u["healthy"].astype(bool).to_numpy(), degree)
                       for u in (e[e.cohort == c].reset_index(drop=True) for c in fc.EXTERNAL)], ignore_index=True)
        out.append((curve, "the cohort's own healthy people, cross-fitted ("
                    + ("lin" if degree == 1 else "quad") + "-own)", t, x))
    return out


def unit_scores(name: str) -> pd.Series:
    """The total score of Eq. (14) of the P4 + REVE ensemble (10 fold models) per unit of a report
    set, keyed as ``sessions`` keys its units."""
    cdir, _, wdir, family = set_spec(name)
    meta = load_meta(cdir, family, 18.0)
    d = rs.cohort_units(meta, wdir, P4_MEMBERS + REVE_MEMBERS)
    key = (d["subject"].astype(str) + "|" + d["session"].astype(str)) if "session" in d else d["stem"]
    return pd.Series(d["total"].to_numpy(), index=key.to_numpy())


def compute(out: str) -> None:
    test, _ = fc.test_split()                   # adults
    test = table13_p4(test)
    ext = fc.external()
    oof = fc.cv_validation()
    meta = {c: load_meta(os.path.join(fc.EXT_ROOT, fc.EXTERNAL[c], "cohorts", f"{c}_v1"))
            for c in ("tdbrain", "dortmund")}
    e = sessions(ext, M + [fc.P4, fc.CB], meta)
    s = sets(test, e)
    a = fc.compare(s, M, deltas=[fc.REVEENS, fc.BOTH], ref=fc.P4ENS)          # Table 31
    for n, x in s:
        for m in M:
            a.loc[n, f"R2 {m}"] = r2(x, m)
    a.to_csv(os.path.join(out, "A.csv"))
    fc.compare(s, [fc.P4, fc.CB], deltas=[fc.CB], ref=fc.P4).to_csv(os.path.join(out, "D.csv"))
    bs = band_sets(test, e[e.cohort.isin(FOUR)])
    b = fc.compare(bs, M, deltas=[fc.REVEENS, fc.BOTH], ref=fc.P4ENS)         # Table 32
    for n, x in bs:
        for m in M:
            b.loc[n, f"bias {m}"] = (x[m] - x.age).mean()
    b.to_csv(os.path.join(out, "B.csv"))
    corr = {"none": (test, ext),                                              # Tables 33, 34
            "lin-all": (fc.corrected(test, M), fc.corrected(ext, M, fit=test)),
            "quad-norm": (fc.gemein(test, M, oof), fc.gemein(ext, M, oof)),
            "quad-norm-H": (fc.gemein(test, M, oof[oof["family"] == "harvard"]),
                            fc.gemein(ext, M, oof[oof["family"] == "harvard"])),
            "quad-ref": (fc.reference_from_oof(test, M, oof), fc.reference_from_oof(ext, M, oof, by=None))}
    rows, deltas = {}, []
    for k, (t, x) in corr.items():
        ek = sessions(x, M, meta)
        c = fc.compare(sets(t, ek), M, deltas=[fc.REVEENS, fc.BOTH], ref=fc.P4ENS)
        for m in M:
            rows[(k, m)] = c[m]
        deltas.append(fc.shown(c, [fc.REVEENS, fc.BOTH])[[f"Δ {fc.REVEENS}", f"Δ {fc.BOTH}"]].assign(correction=k))
        bb = band_sets(t, ek[ek.cohort.isin(FOUR)])
        cb = fc.compare(bb, M)
        for m in M:
            cb[f"bias {m}"] = [(y[m] - y.age).mean() for _, y in bb]
        cb.to_csv(os.path.join(out, f"Cband_{k}.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "C.csv"))
    pd.concat(deltas).to_csv(os.path.join(out, "C_delta.csv"))   # quoted in the text of Tables 33 and 34
    # Table 34, last column: reject the 20 % least confident units of each cohort (total score of
    # the P4 + REVE ensemble, threshold over the whole cohort), then pool as in Table 32
    t = test.assign(keep=False)
    e4 = e[e.cohort.isin(FOUR)].assign(keep=False)
    for name, frame, mask, key in ([(f, t, t.family == f, t.index.to_series()) for f in ("temple", "harvard")]
                                   + [(c, e4, e4.cohort == c, e4["unit"]) for c in FOUR]):
        sc = unit_scores(name).reindex(key[mask].to_numpy()).to_numpy()
        if np.isnan(sc).any():
            raise ValueError(f"{name}: {int(np.isnan(sc).sum())} units without a score")
        frame.loc[mask, "keep"] = sc <= np.quantile(sc, 0.8)
    rb = []
    for name, x in band_sets(t, e4):
        kept = x[x["keep"].astype(bool)]
        rb.append({"": name, "n": len(x), "kept": len(kept), "mae": (kept[fc.BOTH] - kept.age).abs().mean(),
                   "bias": (kept[fc.BOTH] - kept.age).mean()})
    pd.DataFrame(rb).set_index("").to_csv(os.path.join(out, "band_reject.csv"))
    # Table 35: every correction variant, MAE of the P4 + REVE ensemble per report cohort
    var = []
    for curve, fit, tv, ev in variant_frames(test, ext, oof, meta):
        row = {"curve": curve, "fitted on": fit}
        for f in ("temple", "harvard"):
            x = tv[tv.family == f]
            row[f] = (x[fc.BOTH] - x.age).abs().mean()
        for c in fc.EXTERNAL:
            x = ev[ev.cohort == c]
            row[c] = (x[fc.BOTH] - x.age).abs().mean()
        var.append(row)
    pd.DataFrame(var).to_csv(os.path.join(out, "variants.csv"), index=False)


# ------------------------------------------------------------------ Markdown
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
             "| cohort | subset | n | P4 ens. | REVE ens. | P4 + REVE ens. | Δ REVE ens. | Δ P4 + REVE ens. |",
             "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        bv = bold([a.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({minus(format(a.loc[r, 'R2 ' + m], '.2f'))})" for i, m in enumerate(M)]
        lines.append(f"| {coh} | {sub} | {int(a.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(a, rv, r)} | {delta(a, bo, r)} |")
    lines += ["", "Table 32", "",
              "| set | age | n | P4 ens. | REVE ens. | P4 + REVE ens. | Δ REVE ens. | Δ P4 + REVE ens. |",
              "|---|---|---|---|---|---|---|---|"]
    for r in b.index:
        s, age = r.split("|")
        bv = bold([b.loc[r, m] for m in M])
        cells = [f"{bv[i]} ({signed(b.loc[r, 'bias ' + m], 1)})" for i, m in enumerate(M)]
        lines.append(f"| {s if age == '18–29' else ''} | {age} | {int(b.loc[r, 'n']):,} | " + " | ".join(cells)
                     + f" | {delta(b, rv, r)} | {delta(b, bo, r)} |")
    lines += ["", "Table 33", "",
              "| cohort | subset | P4 ens., quad-norm | REVE ens., quad-norm | P4 + REVE ens., quad-norm "
              "| P4 + REVE ens., lin-all | P4 + REVE ens., quad-norm-H | P4 + REVE ens., quad-ref |",
              "|---|---|---|---|---|---|---|---|"]
    for coh, sub, r in ROWS:
        v = [c.loc[r, ("quad-norm", m)] for m in M] + [c.loc[r, (k, bo)] for k in ("lin-all", "quad-norm-H", "quad-ref")]
        lines.append(f"| {coh} | {sub} | " + " | ".join([f"{x:.2f}" for x in v[:2]] + bold(v[2:])) + " |")
    cb = {k: pd.read_csv(os.path.join(out, f"Cband_{k}.csv"), index_col=0) for k in CORRECTIONS}
    rej = pd.read_csv(os.path.join(out, "band_reject.csv"), index_col=0)
    lines += ["", "Table 34", "",
              "| set | age | none | lin-all | quad-norm | quad-norm-H | quad-ref | 20 % rejected (kept) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in cb["none"].index:
        s, age = r.split("|")
        bv = bold([cb[k].loc[r, bo] for k in CORRECTIONS])
        cells = [f"{bv[i]}{NB}({signed(cb[k].loc[r, 'bias ' + bo], 1)})" for i, k in enumerate(CORRECTIONS)]
        cells.append(f"{rej.loc[r, 'mae']:.2f}{NB}({rej.loc[r, 'kept'] / rej.loc[r, 'n']:.0%})".replace("%", NB + "%"))
        label = "external" if s.startswith("TDBRAIN") else s     # the pooled cohorts, named in the caption
        lines.append(f"| {label if age == '18–29' else ''} | {age} | " + " | ".join(cells) + " |")
    # Table 35: correction variants (bold: the lowest of each column)
    v = pd.read_csv(os.path.join(out, "variants.csv"))
    cols = ["temple", "harvard", "tdbrain", "lemon", "dortmund", "srm", "chbp"]
    low = {k: round(v[k].min(), 2) for k in cols}
    lines += ["", "Table 35", "",
              "| curve | fitted on | Temple | Harvard | TDBRAIN | LEMON | Dortmund | SRM | CHBP |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in v.iterrows():
        cells = [f"**{r[k]:.2f}**" if round(r[k], 2) == low[k] else f"{r[k]:.2f}" for k in cols]
        lines.append(f"| {r['curve']} | {r['fitted on']} | " + " | ".join(cells) + " |")
    # Table 36: selective prediction per ensemble (rejection_scores.py on the joined fold models)
    path = os.path.join(out, "rejection_scores.csv")
    if os.path.exists(path):
        rsc = pd.read_csv(path)
        names = {"P4ens": "P4 ens.", "REVEens": "REVE ens.", "P4REVEens": "P4 + REVE ens."}
        scores = [("random", "no rejection"), ("spread", "spread, Eq. (13)"), ("total", "total, Eq. (14)"),
                  ("learned_val+fold", "learned"), ("oracle", "oracle")]
        val = {(m, s, k): x for m, s, k, x in zip(rsc.model, rsc.score, rsc.cohort, rsc.mae_keep80)}
        low = {k: round(min(val[(m, s, k)] for m in names for s, _ in scores[1:4]), 2) for k in REPORT}
        lines += ["", "Table 36", "",
                  "| ensemble | score | Temple | Harvard | TDBRAIN | LEMON | Dortmund | SRM | CHBP |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for m, mn in names.items():
            for i, (s, sn) in enumerate(scores):
                cells = []
                for k in REPORT:
                    x = val[(m, s, k)]
                    cells.append(f"**{x:.2f}**" if s not in ("random", "oracle") and round(x, 2) == low[k] else f"{x:.2f}")
                lines.append(f"| {mn if i == 0 else ''} | {sn} | " + " | ".join(cells) + " |")
    # Table 37: n, mean age, all ages with its half-width, age groups as the mean gap only
    lines += ["", "Table 37", "",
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
    # Table 39: the P4 + REVE ensemble against the best published result per cohort
    path = os.path.join(out, "cohort_table.csv")
    if os.path.exists(path):
        ct = pd.read_csv(path)
        ct = ct[ct.model == "P4REVEens"]
        lines += ["", "Table 39", "",
                  "| cohort | n (people) | ours | ours, 20 % rejected | ours, quad-norm "
                  "| best published | Δ ours | Δ ours, 20 % rejected |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, cohort, group, arow, pub, ref in PUBLISHED:
            none = ct[(ct.cohort == cohort) & (ct.group == group) & (ct.rejection == "none")].iloc[0]
            kept = ct[(ct.cohort == cohort) & (ct.group == group) & (ct.rejection == "reject 20% (total)")].iloc[0]
            if abs(none.mae - a.loc[arow, bo]) > 0.005:
                raise ValueError(f"{label}: cohort table {none.mae:.3f} != Table 31 {a.loc[arow, bo]:.3f}")
            qn = c.loc[arow, ("quad-norm", bo)]
            pub_cell = f"{pub:.2f}, {ref}" if pub is not None else ref
            people = f"{int(none.n):,}{NB}({int(none.n_subjects):,})"
            d1 = signed(none.mae - pub) if pub is not None else "–"
            d2 = signed(kept.mae - pub) if pub is not None else "–"
            lines.append(f"| {label} | {people} | {none.mae:.2f}{NB}({minus(format(none.r2, '.2f'))}) "
                         f"| {kept.mae:.2f}{NB}({kept.kept_share:.0%}) | {qn:.2f} | {pub_cell} | {d1} | {d2} |"
                         .replace("%)", NB + "%)"))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", default="tables", choices=["prepare", "tables"])
    ap.add_argument("--out", default="docs/data/external_eval/tech_report/fm_encoders")
    ap.add_argument("--report-eval", default=REPORT_EVAL, help="where 'prepare' writes the joined evaluation files")
    ap.add_argument("--tables-only", action="store_true", help="re-format saved CSVs without recomputing")
    args = ap.parse_args()
    if args.step == "prepare":
        prepare(args.report_eval)
        return
    os.makedirs(args.out, exist_ok=True)
    if not args.tables_only:
        compute(args.out)
    md = markdown(args.out)
    with open(os.path.join(args.out, "tables.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()

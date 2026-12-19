#!/usr/bin/env python
"""Tables of ``docs/healthy_scale_followup.md``: the brain-age gap of pathology groups against
healthy people on the out-of-fold recordings of the five ``P4F_LN_L1`` fold models, and read-outs
of a healthy-scale age fitted on the fold models' pooled features.

``measure``   Section 2: every validation-fold recording with the prediction of the fold model
              that did not train on it (``labram/eval/fm_compare.py::cv_validation``). Writes
              ``groups.csv`` (gap per source and group against the healthy curve, Eq. (2.3), and
              against the 10-year bands of ``scripts/status_counterfactual.py::brain_age_gap``),
              ``contrasts.csv`` (age- and sex-matched contrasts, Eq. (2.4)) and
              ``reference_support.csv`` (reference recordings per source and age band).
``readouts``  Section 3: per fold model, read-outs fitted on the pooled features of its
              validation fold (``scripts/pooled_features.py``), cross-fitted by person, and the
              same read-outs fitted on the whole validation fold and applied to the test split
              (mean over the five fold models). Writes the per-recording values to ``--work``
              (outside git) and ``readout_scale.csv``, ``readout_groups.csv``,
              ``readout_contrasts.csv``, ``readout_correlation.csv`` (and ``*_test.csv``) to
              ``--out``.
``correlation`` ``readout_correlation{,_test}.csv`` alone (Eq. (3.11)), from the per-recording
              values a ``readouts`` call left in ``--work``.
``within``    Section 5: a read-out fitted on how a person's features change between that
              person's recordings (Eqs. (5.1), (5.2)), next to the plain model, and the change
              per year within a person of every read-out per group of people (Eq. (5.3)).
              Needs the files of ``readouts`` in ``--work``; writes ``within_*.csv``.
``strict``    Section 6: the Harvard gap with stricter dementia groups (Alzheimer's code,
              anti-dementia drug, number of codes) and a stricter healthy group, from the
              patient's ICD-10 and ATC code lists of the Harvard index. Writes ``strict_*.csv``.

Aggregates only; cells under 10 recordings or 10 people are suppressed.

    python scripts/healthy_scale_report.py measure --out docs/data/healthy_scale
    python scripts/healthy_scale_report.py readouts --out docs/data/healthy_scale \\
        --features /data/runs/heedb/healthy_scale/features --work /data/runs/heedb/healthy_scale
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import status_counterfactual as sc  # noqa: E402
from labram.eval import healthy_scale as hs  # noqa: E402

COHORT = "/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1"
TARGETS = "multitask_targets_v3.npz"
TARGET_GROUPS = ("dementia", "stroke")
AGE_SPLITS = ((18, 60), (60, 70), (70, 80), (80, 200))
BANDS = (18, 30, 40, 50, 60, 70, 80, 200)
READOUTS = ("plain", "refit", "cascade", "balanced", "healthy", "healthy_own", "trajectory")    # ages (years)
SCORES = ("distance",) + tuple(f"score_{g}" for g in TARGET_GROUPS)                # not ages


# ------------------------------------------------------------------ frames
def labels() -> pd.DataFrame:
    """recording -> ``true_<class>`` columns of the v3 targets (status, diagnosis groups, gate)."""
    z = np.load(os.path.join(COHORT, TARGETS), allow_pickle=True)
    return pd.DataFrame(z["targets"], index=[str(s) for s in z["stems"]],
                        columns=[f"true_{sc.short(n)}" for n in z["names"]])


def cohort_frame(recordings) -> pd.DataFrame:
    """One row per recording: age, sex, subject, family, the label columns and ``ref`` (1 healthy
    reference, 0 outside, NaN unknown; ``status_counterfactual.reference_mask``)."""
    c = pd.read_parquet(os.path.join(COHORT, "cohort.parquet")).set_index("stem")
    x = pd.DataFrame({"recording": [str(r) for r in recordings]})
    x["age"] = x["recording"].map(c["age"]).astype(float)
    x["sex"] = x["recording"].map(c["sex"]).astype(object)
    x = sc.add_groups(x.join(labels(), on="recording"), COHORT)
    x["ref"] = sc.reference_mask(x)
    return x


def diagnosis_columns(x) -> list:
    return [c for c in x.columns if c.startswith("true_") and c not in ("true_status_abnormal", f"true_{sc.short(sc.GATE)}")]


def group_masks(x: pd.DataFrame) -> dict:
    """name -> mask: reference / outside / unknown (with and without a health record), every
    diagnosis group, and the target groups per age range."""
    ref = x["ref"].to_numpy()
    record = x["true_epilepsy"].notna().to_numpy()
    out = {"reference": ref == 1, "outside": ref == 0, "unknown": np.isnan(ref),
           "unknown, health record": np.isnan(ref) & record, "unknown, no health record": np.isnan(ref) & ~record}
    for c in diagnosis_columns(x):
        out[c[len("true_"):]] = (x[c] == 1).to_numpy()
    age = x["age"].to_numpy()
    for g in TARGET_GROUPS:
        for lo, hi in AGE_SPLITS:
            out[f"{g} {sc.band_label(lo, hi)}"] = out[g] & (age >= lo) & (age < hi)
    return out


def contrast_sets(x: pd.DataFrame) -> tuple:
    """(targets, contrasts): name -> mask. The contrast groups hold no recording of a patient with
    dementia or stroke."""
    g = group_masks(x)
    dem, stroke = g["dementia"], g["stroke"]
    clean = ~dem & ~stroke
    mild = (g.get("headache_disorders", False) | g.get("sleep_disorders", False)) & clean
    targets = {"dementia": dem, "stroke": stroke, "dementia, no stroke": dem & ~stroke,
               "stroke, no dementia": stroke & ~dem, "headache or sleep": mild, "unknown": g["unknown"]}
    contrasts = {"headache or sleep": mild, "any other patient": g["outside"] & clean,
                 "reference": g["reference"], "unknown": g["unknown"]}
    return targets, contrasts


def _drop_suppressed(t: pd.DataFrame) -> pd.DataFrame:
    if "suppressed" in t:
        t = t[t["suppressed"] != True]                               # noqa: E712
    return t.drop(columns=["suppressed"], errors="ignore")


def group_table(x, columns, n_boot, subtract_age=True) -> pd.DataFrame:
    masks = group_masks(x)
    parts = []
    for col in columns:
        t = _drop_suppressed(hs.curve_adjusted_gap(x, col, masks, x["ref"] == 1, n_boot=n_boot,
                                                   subtract_age=subtract_age))
        t.insert(0, "model", col)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def contrast_table(x, columns, n_boot, pairs=None, subtract_age=True) -> pd.DataFrame:
    targets, contrasts = contrast_sets(x)
    parts = []
    for col in columns:
        for tn, t in targets.items():
            for cn, c in contrasts.items():
                if tn == cn or (pairs is not None and (tn, cn) not in pairs):
                    continue
                r = _drop_suppressed(hs.matched_contrast(x, col, t, c, n_boot=n_boot, subtract_age=subtract_age))
                r.insert(0, "contrast", cn)
                r.insert(0, "target", tn)
                r.insert(0, "model", col)
                parts.append(r)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ measure (Section 2)
def measure(args):
    from labram.eval import fm_compare as fc
    models = {fc.P4F: "P4F", fc.RV: "REVE", fc.PAIRF: "P4F + REVE"}
    pred = fc.cv_validation(min_age=18.0)[list(models) + ["fold"]].rename(columns=models)
    x = cohort_frame(pred.index).join(pred, on="recording")
    cols = list(models.values())
    groups = group_table(x, cols, args.n_boot)
    band = []                                                           # the 10-year bands of the HABA doc
    for col in cols:
        b = sc.brain_age_gap(x.assign(pred_factual=x[col]), n_boot=args.n_boot)
        b = b[(b.get("suppressed") != True) & b["kind"].isin(["reference", "pathology"])]   # noqa: E712
        b = b[b["family"] != "all"].assign(model=col)
        b["group"] = b["group"].replace({"inside": "reference"})
        band.append(b[["model", "family", "group", "adj_factual", "adj_factual_lo", "adj_factual_hi"]])
    band = pd.concat(band).rename(columns={"adj_factual": "band", "adj_factual_lo": "band_lo", "adj_factual_hi": "band_hi"})
    groups = groups.merge(band, on=["model", "family", "group"], how="left")
    groups.to_csv(os.path.join(args.out, "groups.csv"), index=False)
    contrast_table(x, cols, args.n_boot).to_csv(os.path.join(args.out, "contrasts.csv"), index=False)
    ref = x[x["ref"] == 1]
    lab = [sc.band_label(lo, hi) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    support = (ref.assign(band=pd.cut(ref["age"], BANDS, right=False, labels=lab))
               .groupby(["family", "band"], observed=False)
               .agg(n=("age", "size"), people=("subject", "nunique")).reset_index())
    support = support[(support["n"] >= hs.MIN_N) & (support["people"] >= hs.MIN_SUBJECTS)]
    support.to_csv(os.path.join(args.out, "reference_support.csv"), index=False)
    print(f"{len(x)} recordings, {x['subject'].nunique()} people")
    show = groups[(groups["model"] == "P4F") & (groups["family"] == "harvard")]
    print(show[["group", "n", "people", "age", "gap", "adj", "adj_lo", "adj_hi", "d", "band"]].round(2).to_string(index=False))
    c = pd.read_csv(os.path.join(args.out, "contrasts.csv"))
    print(c[(c["model"] == "P4F") & (c["family"] == "harvard")]
          [["target", "contrast", "n_target", "n_contrast", "covered", "diff", "diff_lo", "diff_hi"]].round(2).to_string(index=False))


# ------------------------------------------------------------------ read-outs (Section 3)
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def status_inputs(x: pd.DataFrame) -> np.ndarray:
    """[n, k] inputs of the cascade read-outs: report status, every diagnosis group (unknown = 0),
    "no report" and "no health record"."""
    cols = ["true_status_abnormal"] + diagnosis_columns(x)
    return np.column_stack([np.nan_to_num(x[cols].to_numpy(float)), x["true_status_abnormal"].isna().to_numpy(float),
                            x["true_epilepsy"].isna().to_numpy(float)])


def age_balance(x: pd.DataFrame, min_positive: int = 30, clip: float = 10.0) -> np.ndarray:
    """Recording weights (Eq. (3.3)): inside each source, every age band of ``BANDS`` gets the same
    share of abnormal reports and of each diagnosis group with at least ``min_positive`` recordings."""
    w = np.ones(len(x))
    band = np.digitize(x["age"].to_numpy(), BANDS[1:-1])
    for source in x["family"].unique():
        s = (x["family"] == source).to_numpy()
        a = np.nan_to_num(x.loc[s, ["true_status_abnormal"] + diagnosis_columns(x)].to_numpy(float)) > 0
        a = a[:, a.sum(0) >= min_positive]
        if a.shape[1]:
            w[s] = hs.balance_weights(band[s], a, clip=clip)
    return w


def fit_best(z, age, subjects, alphas=ALPHAS, **kw) -> dict:
    """:func:`healthy_scale.fit_readout` with the penalty chosen on a fifth of the fit sample's
    people (lowest weighted mean absolute error), then fitted on the whole fit sample."""
    hold = hs.person_parts(subjects, 5, 1) == 0
    w = kw.get("weights")
    part = lambda m: {k: (None if v is None else np.asarray(v)[m]) for k, v in kw.items()}   # noqa: E731
    err = []
    for a in alphas:
        m = hs.fit_readout(z[~hold], age[~hold], alpha=a, **part(~hold))
        keep = None if kw.get("keep") is None else kw["keep"][hold]
        e = np.abs(hs.apply_readout(m, z[hold], keep) + _cov_term(m, kw.get("covariates"), hold) - age[hold])
        err.append(np.average(e, weights=None if w is None else np.asarray(w)[hold]))
    best = alphas[int(np.argmin(err))]
    return {**hs.fit_readout(z, age, alpha=best, **kw), "alpha": best}


def _cov_term(model, covariates, rows):
    """The labelled inputs' contribution on ``rows`` (used only to choose the penalty: the fit is
    judged with its labels, as it was fitted)."""
    if covariates is None or not len(model["cov_coef"]):
        return 0.0
    return np.nan_to_num(np.asarray(covariates, float)[rows]) @ model["cov_coef"]


def fold_readouts(x: pd.DataFrame, z: np.ndarray, x_new: pd.DataFrame = None, z_new: np.ndarray = None,
                  components: int = 32, shrink: float = 0.1, score_alpha: float = 0.1, min_own: int = 100,
                  seed: int = 0) -> pd.DataFrame:
    """The read-outs of one fold model. ``x`` / ``z``: frame and pooled features of its validation
    fold. Without ``x_new`` every recording gets the read-outs fitted on the other people of the
    fold (five parts); with it the read-outs are fitted on the whole fold and applied to ``z_new``.
    Columns: ``refit`` (Eq. (3.1), all recordings), ``cascade`` (Eq. (3.2)), ``balanced`` (Eq. (3.2)
    with the weights of Eq. (3.3)), ``healthy`` (Eq. (3.1), reference recordings only),
    ``healthy_own`` (the same fitted on the reference recordings of the recording's own source, for a
    source with at least ``min_own`` of them), ``trajectory`` and ``distance`` (Eqs. (3.5), (3.6)),
    and ``score_<group>`` (Eq. (3.7)): a
    ridge read-out of the group's label fitted with age, sex and source as further inputs that are
    left out at prediction, i.e. what the features say about the diagnosis beyond the age."""
    age, sub, family = x["age"].to_numpy(float), x["subject"].to_numpy(), x["family"].to_numpy()
    src = (family == "harvard").astype(float)[:, None]
    ref = (x["ref"] == 1).to_numpy()
    S = status_inputs(x)

    design = np.column_stack([hs.curve_design(age, x["sex"])[:, 1:], src])      # age, sex and source
    known = {g: x[f"true_{g}"].notna().to_numpy() for g in TARGET_GROUPS}

    def fit(m):
        r = m & ref
        scores = {f"score_{g}": hs.fit_readout(z[m & known[g]], (x[f"true_{g}"] == 1).to_numpy(float)[m & known[g]],
                                               covariates=design[m & known[g]], alpha=score_alpha)
                  for g in TARGET_GROUPS}                              # Eq. (3.7): the label given age, sex, source
        return {**scores, "refit": fit_best(z[m], age[m], sub[m], keep=src[m]),
                "cascade": fit_best(z[m], age[m], sub[m], keep=src[m], covariates=S[m]),
                "balanced": fit_best(z[m], age[m], sub[m], keep=src[m], covariates=S[m], weights=age_balance(x[m])),
                "healthy": fit_best(z[r], age[r], sub[r], keep=src[r]),
                "healthy_own": {f: fit_best(z[r & (family == f)], age[r & (family == f)], sub[r & (family == f)])
                                for f in np.unique(family) if (r & (family == f)).sum() >= min_own},
                "trajectory": hs.HealthyTrajectory(components, shrink).fit(z[r], age[r], family[r])}

    def predict(models, zz, xx):
        s = (xx["family"] == "harvard").to_numpy(float)[:, None]
        fam = xx["family"].to_numpy()
        loc, d2 = models["trajectory"].locate(zz, fam)
        own = hs.apply_readout(models["healthy"], zz, s)            # a source with too few reference recordings
        for f, model in models["healthy_own"].items():
            own[fam == f] = hs.apply_readout(model, zz[fam == f])
        return np.column_stack([hs.apply_readout(models[k], zz, s) for k in ("refit", "cascade", "balanced", "healthy")]
                               + [own, loc, d2] + [hs.apply_readout(models[f"score_{g}"], zz) for g in TARGET_GROUPS])
    names = (["refit", "cascade", "balanced", "healthy", "healthy_own", "trajectory", "distance"]
             + [f"score_{g}" for g in TARGET_GROUPS])
    if x_new is not None:
        return pd.DataFrame(predict(fit(np.ones(len(x), bool)), z_new, x_new), columns=names, index=x_new.index)
    parts = hs.person_parts(sub, 5, seed)
    out = hs.cross_fit(fit, lambda models, rows: predict(models, z[rows], x[rows]), parts)
    return pd.DataFrame(out, columns=names, index=x.index)


def scale_table(x: pd.DataFrame, columns, n_boot: int) -> pd.DataFrame:
    """Accuracy of each read-out as an age, per source and for the healthy reference: MAE, mean
    gap, slope of the gap on the age (Eq. (3.8)) and the paired MAE difference to ``plain``."""
    rows = []
    for family in ["all"] + sorted(x["family"].unique()):
        f = x if family == "all" else x[x["family"] == family]
        for subset, d in (("all", f), ("reference", f[f["ref"] == 1])):
            for col in columns:
                e = (d[col] - d["age"]).to_numpy()
                diff, lo, hi = sc._boot(np.abs(e) - np.abs((d["plain"] - d["age"]).to_numpy()), d["subject"].to_numpy(), n_boot)
                rows.append({"family": family, "subset": subset, "readout": col, "n": len(d),
                             "people": d["subject"].nunique(), "mae": float(np.abs(e).mean()), "gap": float(e.mean()),
                             "slope": float(np.polyfit(d["age"].to_numpy(), e, 1)[0]), "sd": float(e.std()),
                             "mae_vs_plain": diff, "mae_vs_plain_lo": lo, "mae_vs_plain_hi": hi})
    return pd.DataFrame(rows)


def standardised_contrasts(x: pd.DataFrame, columns, groups: pd.DataFrame, n_boot: int, pairs) -> pd.DataFrame:
    """Matched contrasts (Eq. (2.4)) of each read-out in years, in units of the read-out's
    reference spread (Eq. (3.9)) and, in those units, against ``plain`` (Eq. (3.10), paired)."""
    sd = groups[groups["group"] == "reference"].set_index(["model", "family"])["sd_ref"]
    y = x.copy()
    for col in columns:
        age = 0.0 if col in SCORES else y["age"]
        y[f"std_{col}"] = (y[col] - age) / y["family"].map(lambda f: sd.get((col, f), np.nan))
        y[f"dstd_{col}"] = y[f"std_{col}"] - (y["plain"] - y["age"]) / y["family"].map(lambda f: sd.get(("plain", f), np.nan))
    ages, scores = [c for c in columns if c not in SCORES], [c for c in columns if c in SCORES]
    years = pd.concat([contrast_table(x, ages, n_boot, pairs)]
                      + ([contrast_table(x, scores, n_boot, pairs, subtract_age=False)] if scores else []))
    keys = ["model", "target", "contrast", "family"]
    std = contrast_table(y, [f"std_{c}" for c in columns], n_boot, pairs, subtract_age=False)
    std["model"] = std["model"].str[len("std_"):]
    dstd = contrast_table(y, [f"dstd_{c}" for c in columns], n_boot, pairs, subtract_age=False)
    dstd["model"] = dstd["model"].str[len("dstd_"):]
    out = years.merge(std[keys + ["diff", "diff_lo", "diff_hi"]].rename(
        columns={"diff": "std", "diff_lo": "std_lo", "diff_hi": "std_hi"}), on=keys)
    return out.merge(dstd[keys + ["diff", "diff_lo", "diff_hi"]].rename(
        columns={"diff": "std_vs_plain", "diff_lo": "std_vs_plain_lo", "diff_hi": "std_vs_plain_hi"}), on=keys)


def gap_correlation(x: pd.DataFrame, columns, scores=None) -> pd.DataFrame:
    """Per source, the correlation of each read-out with the plain model's gap (Eq. (3.11)): the gap
    of an age read-out, or the value of a score, after a least-squares cubic of the age over the
    source's recordings has been taken out of both."""
    rows = []
    scores = SCORES if scores is None else scores
    for family, f in x.groupby("family"):
        A = np.vander((f["age"].to_numpy(float) - 50.0) / 20.0, 4)
        v = np.column_stack([f[c].to_numpy(float) - (0.0 if c in scores else f["age"].to_numpy(float)) for c in columns])
        r = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        plain = r[:, list(columns).index("plain")]
        rows += [{"family": family, "readout": c, "n": len(f), "people": f["subject"].nunique(),
                  "r_plain": float(np.corrcoef(r[:, j], plain)[0, 1])} for j, c in enumerate(columns)]
    return pd.DataFrame(rows)


PAIRS = {(t, c) for t in ("dementia", "stroke", "dementia, no stroke", "stroke, no dementia")
         for c in ("headache or sleep", "any other patient", "reference")} | {("headache or sleep", "reference")}


def readout_tables(x: pd.DataFrame, out: str, suffix: str, n_boot: int, ages=READOUTS, scores=SCORES,
                   prefix: str = "readout"):
    """``<prefix>_{scale,groups,contrasts,correlation}<suffix>.csv`` for the age columns ``ages``
    and the columns ``scores`` that are not ages (a subset of ``SCORES``)."""
    cols, scores = list(ages), list(scores)
    scale_table(x, cols, n_boot).to_csv(os.path.join(out, f"{prefix}_scale{suffix}.csv"), index=False)
    groups = pd.concat([group_table(x, cols, n_boot)]
                       + ([group_table(x, scores, n_boot, subtract_age=False)] if scores else []), ignore_index=True)
    groups.to_csv(os.path.join(out, f"{prefix}_groups{suffix}.csv"), index=False)
    con = standardised_contrasts(x, cols + scores, groups, n_boot, PAIRS)
    con.to_csv(os.path.join(out, f"{prefix}_contrasts{suffix}.csv"), index=False)
    gap_correlation(x, cols + scores).to_csv(os.path.join(out, f"{prefix}_correlation{suffix}.csv"), index=False)
    return groups, con


def correlation(args):
    """``readout_correlation{,_test}.csv`` from the per-recording values a ``readouts`` call left in ``--work``."""
    for name, suffix in (("oof", ""), ("test", "_test")):
        x = pd.read_parquet(os.path.join(args.work, f"readouts_{name}.parquet"))
        t = gap_correlation(x, list(READOUTS) + list(SCORES))
        t.to_csv(os.path.join(args.out, f"readout_correlation{suffix}.csv"), index=False)
        print(name)
        print(t.pivot(index="readout", columns="family", values="r_plain").round(2).to_string())


def readouts(args):
    os.makedirs(args.work, exist_ok=True)
    oof, test = [], []
    for run in args.runs:
        v = np.load(os.path.join(args.features, f"{run}_val.npz"), allow_pickle=True)
        x = cohort_frame(v["recordings"]).assign(plain=v["pred"], run=run)
        keep = (x["age"] >= 18).to_numpy() & x["age"].notna().to_numpy()
        x, z = x[keep].reset_index(drop=True), v["z"][keep]
        oof.append(pd.concat([x, fold_readouts(x, z)], axis=1))
        t = np.load(os.path.join(args.features, f"{run}_test.npz"), allow_pickle=True)
        xt = cohort_frame(t["recordings"]).assign(plain=t["pred"], run=run)
        test.append(pd.concat([xt, fold_readouts(x, z, xt, t["z"])], axis=1))
        print(f"{run}: {len(x)} validation ({int((x['ref'] == 1).sum())} reference) and {len(xt)} test recordings",
              flush=True)
    oof = pd.concat(oof, ignore_index=True)
    if oof["recording"].duplicated().any():
        raise ValueError("a recording is in two validation folds")
    values = list(READOUTS) + list(SCORES)
    test = pd.concat(test, ignore_index=True)
    first = test.drop_duplicates("recording").drop(columns=values + ["run"]).set_index("recording")
    test = first.join(test.groupby("recording")[values].mean()).reset_index()     # mean over the fold models
    test = test[test["age"] >= 18].reset_index(drop=True)
    oof.to_parquet(os.path.join(args.work, "readouts_oof.parquet"))
    test.to_parquet(os.path.join(args.work, "readouts_test.parquet"))
    for name, x, suffix in (("out of fold", oof, ""), ("test", test, "_test")):
        groups, con = readout_tables(x, args.out, suffix, args.n_boot)
        s = pd.read_csv(os.path.join(args.out, f"readout_scale{suffix}.csv"))
        print(f"\n== {name}: {len(x)} recordings, {x['subject'].nunique()} people")
        print(s[s["subset"] == "reference"].round(3).to_string(index=False))
        show = groups[(groups["family"] == "harvard") & groups["group"].isin(
            ["outside", "unknown", "dementia", "stroke", "headache_disorders", "sleep_disorders"])]
        print(show[["model", "group", "n", "adj", "adj_lo", "adj_hi", "d"]].round(2).to_string(index=False))
        print(con[con["family"] == "harvard"][["model", "target", "contrast", "diff", "diff_lo", "diff_hi", "std",
                                               "std_vs_plain", "std_vs_plain_lo", "std_vs_plain_hi"]].round(2).to_string(index=False))


# ------------------------------------------------------------------ change within a person (Section 5)
HEEDB_INDEX = "/data/datasets/HEEDB/v4.1/index/heedb_index.parquet"
MED_FLAGS = ("med_benzodiazepine", "med_antiseizure", "med_antipsychotic", "med_opioid", "med_barbiturate",
             "med_anesthetic")
WITHIN_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
WITHIN = ("plain", "refit", "within", "within_healthy")


def clinical_detail(x: pd.DataFrame) -> pd.DataFrame:
    """``x`` with the Harvard index columns of each recording (recording time, the patient's ICD-10
    and ATC code lists, vital status, medication flags); empty for Temple recordings."""
    cols = ["stem", "start_time", "icd_codes", "atc_codes", "deceased", *MED_FLAGS]
    ix = pd.read_parquet(HEEDB_INDEX, columns=cols).drop_duplicates("stem").set_index("stem")
    return x.join(ix, on="recording")


def recording_time(x: pd.DataFrame) -> np.ndarray:
    """Time of each recording in years, for differences within a person: the recording date of the
    Harvard index (dates are shifted per patient, intervals kept), the age in whole years for
    Temple (its session dates are not in the index)."""
    t = x["age"].to_numpy(float).copy()
    if "start_time" not in x:
        x = clinical_detail(x)
    dated = x["start_time"].notna().to_numpy() & (x["family"] == "harvard").to_numpy()
    t[dated] = (x.loc[dated, "start_time"] - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy() / (365.25 * 86400)
    return t


def fit_within_best(z, time, subjects, alphas=WITHIN_ALPHAS) -> dict:
    """:func:`healthy_scale.fit_within` with the penalty chosen on a fifth of the people (lowest
    squared error of the time within a person), then fitted on all of them."""
    hold = hs.person_parts(subjects, 5, 1) == 0
    err = []
    for a in alphas:
        m = hs.fit_within(z[~hold], time[~hold], subjects[~hold], alpha=a)
        svt, stt, svv, _ = hs.within_sums(hs.apply_readout(m, z[hold]), time[hold], subjects[hold])
        err.append(svv.sum() - 2 * svt.sum() + stt.sum())            # sum of (centred value - centred time)^2
    best = alphas[int(np.argmin(err))]
    return {**hs.fit_within(z, time, subjects, alpha=best), "alpha": best}


def fold_within(x: pd.DataFrame, z: np.ndarray, time: np.ndarray, x_new: pd.DataFrame = None,
                z_new: np.ndarray = None, seed: int = 0):
    """The within-person read-outs of one fold model (Eqs. (5.1), (5.2)). The direction is fitted
    on people of the fit sample with more than one recording: for ``within`` the people without
    dementia and without stroke, for ``within_healthy`` the people all of whose recordings are
    reference recordings. Its level, its source constant and its unit are then set on the reference
    recordings of the fit sample, so the result reads as an age.
    Returns (frame with the two columns, list of fit summaries)."""
    age, sub = x["age"].to_numpy(float), x["subject"].to_numpy()
    src = (x["family"] == "harvard").to_numpy(float)
    ref = (x["ref"] == 1).to_numpy()
    people = lambda rows: np.isin(sub, np.unique(sub[rows]))                             # noqa: E731
    samples = {"within": ~people(np.logical_or.reduce([(x[f"true_{g}"] == 1).to_numpy() for g in TARGET_GROUPS])),
               "within_healthy": ~people(~ref)}
    info = []

    def fit(m):
        out = {}
        for name, sample in samples.items():
            f, r = m & sample, m & ref
            model = fit_within_best(z[f], time[f], sub[f])
            design = np.column_stack([np.ones(r.sum()), src[r], hs.apply_readout(model, z[r])])
            cal, *_ = np.linalg.lstsq(design, age[r], rcond=None)    # Eq. (5.2): level, source, unit
            _, stt, _, _ = hs.within_sums(time[f], time[f], sub[f])
            info.append({"readout": name, "people": int((stt > 0).sum()), "alpha": model["alpha"], "unit": float(cal[2])})
            out[name] = (model, cal)
        return out

    def predict(models, zz, source):
        return np.column_stack([cal[0] + cal[1] * source + cal[2] * hs.apply_readout(model, zz)
                                for model, cal in (models[k] for k in samples)])
    if x_new is not None:
        value = predict(fit(np.ones(len(x), bool)), z_new, (x_new["family"] == "harvard").to_numpy(float))
        return pd.DataFrame(value, columns=list(samples), index=x_new.index), info
    parts = hs.person_parts(sub, 5, seed)
    value = hs.cross_fit(fit, lambda models, rows: predict(models, z[rows], src[rows]), parts)
    return pd.DataFrame(value, columns=list(samples), index=x.index), info


def follow_up_support(x: pd.DataFrame, time: np.ndarray, min_span: float = 1.0) -> pd.DataFrame:
    """Per source: people, people with more than one recording, and people whose recordings span at
    least ``min_span`` years, with their recordings and the quartiles of their span."""
    p = (pd.DataFrame({"family": x["family"].to_numpy(), "subject": x["subject"].to_numpy(), "time": time})
         .groupby(["family", "subject"])["time"].agg(n="size", span=lambda t: t.max() - t.min()).reset_index())
    rows = []
    for family, f in p.groupby("family"):
        rep, long = f[f["n"] >= 2], f[f["span"] >= min_span]
        q = long["span"].quantile([0.25, 0.5, 0.75]).to_numpy()
        rows.append({"family": family, "people": len(f), "recordings": int(f["n"].sum()),
                     "people_repeat": len(rep), "recordings_repeat": int(rep["n"].sum()),
                     "people_followed": len(long), "recordings_followed": int(long["n"].sum()),
                     "span_q25": q[0], "span_median": q[1], "span_q75": q[2]})
    return pd.DataFrame(rows)


def tracking_table(x: pd.DataFrame, time: np.ndarray, columns, n_boot: int) -> pd.DataFrame:
    """Per source and age range: how well each column follows the time within a person, and the
    paired differences to ``plain`` (:func:`healthy_scale.within_tracking`)."""
    old = (x.groupby("subject")["age"].transform("mean") >= 60).to_numpy()
    rows = []
    for family in ["all"] + sorted(x["family"].unique()):
        for ages, keep in (("all", np.ones(len(x), bool)), ("60+", old)):
            m = keep & ((x["family"] == family).to_numpy() if family != "all" else True)
            t = hs.within_tracking({c: x[c].to_numpy(float)[m] for c in columns}, time[m], x["subject"].to_numpy()[m],
                                   "plain", n_boot=n_boot)
            rows.append(t.assign(family=family, ages=ages))
    return pd.concat(rows, ignore_index=True)


def rate_table(x: pd.DataFrame, time: np.ndarray, columns, n_boot: int) -> pd.DataFrame:
    """Within-person change per year (Eq. (5.3)) of each column, per source, group of people and
    age range (all people; people whose mean age is 60 or more), with the differences of the
    dementia and stroke groups to the headache-or-sleep group and to the reference."""
    targets, contrasts = contrast_sets(x)
    groups = {"all": np.ones(len(x), bool), "reference": contrasts["reference"],
              "headache or sleep": targets["headache or sleep"], "any other patient": contrasts["any other patient"],
              "dementia": targets["dementia"], "stroke": targets["stroke"]}
    compare = [(t, c) for t in ("dementia", "stroke") for c in ("headache or sleep", "reference")]
    old = (x.groupby("subject")["age"].transform("mean") >= 60).to_numpy()
    rows = []
    for family in ["all"] + sorted(x["family"].unique()):
        for ages, keep in (("all", np.ones(len(x), bool)), ("60+", old)):
            m = keep & ((x["family"] == family).to_numpy() if family != "all" else True)
            for col in columns:
                t = hs.within_rate(x[col].to_numpy(float)[m], time[m], x["subject"].to_numpy()[m],
                                   {k: v[m] for k, v in groups.items()}, compare, n_boot=n_boot)
                rows.append(t.assign(family=family, ages=ages, readout=col))
    return pd.concat(rows, ignore_index=True)


def within(args):
    """Section 5: the within-person read-out next to the plain model, and the change per year
    within a person of every read-out."""
    oof, test, fits = [], [], []
    for run in args.runs:
        v = np.load(os.path.join(args.features, f"{run}_val.npz"), allow_pickle=True)
        x = cohort_frame(v["recordings"]).assign(plain=v["pred"], run=run)
        keep = (x["age"] >= 18).to_numpy() & x["age"].notna().to_numpy()
        x, z = x[keep].reset_index(drop=True), v["z"][keep]
        time = recording_time(x)
        value, info = fold_within(x, z, time)
        oof.append(pd.concat([x[["recording"]], value], axis=1))
        t = np.load(os.path.join(args.features, f"{run}_test.npz"), allow_pickle=True)
        xt = cohort_frame(t["recordings"])
        value, whole = fold_within(x, z, time, xt, t["z"])
        test.append(pd.concat([xt[["recording"]], value], axis=1))
        fits += [{"run": run, "fit": "cross-fit", **i} for i in info] + [{"run": run, "fit": "whole fold", **i} for i in whole]
        print(f"{run}: {len(x)} validation recordings, fit summaries {whole}", flush=True)
    fits = pd.DataFrame(fits)
    fits.groupby(["readout", "run", "fit"]).agg(people=("people", "mean"), alpha=("alpha", "median"), unit=("unit", "mean")) \
        .reset_index().to_csv(os.path.join(args.out, "within_fit.csv"), index=False)
    frames = {}
    for name, part in (("oof", pd.concat(oof)), ("test", pd.concat(test).groupby("recording", as_index=False).mean())):
        base = pd.read_parquet(os.path.join(args.work, f"readouts_{name}.parquet"))    # of a ``readouts`` call
        frames[name] = base.merge(part, on="recording", how="inner", validate="one_to_one")
        if len(frames[name]) != len(base):
            raise ValueError(f"{name}: {len(base)} recordings with read-outs, {len(frames[name])} with the within-person one")
        frames[name].to_parquet(os.path.join(args.work, f"within_{name}.parquet"))
    for name, suffix in (("oof", ""), ("test", "_test")):
        x = frames[name]
        groups, con = readout_tables(x, args.out, suffix, args.n_boot, ages=WITHIN, scores=(), prefix="within")
        columns, time = list(READOUTS) + list(WITHIN[2:]), recording_time(x)
        rates = rate_table(x, time, columns, args.n_boot)
        rates.to_csv(os.path.join(args.out, f"within_rates{suffix}.csv"), index=False)
        track = tracking_table(x, time, columns, args.n_boot)
        track.to_csv(os.path.join(args.out, f"within_tracking{suffix}.csv"), index=False)
        follow_up_support(x, time).to_csv(os.path.join(args.out, f"within_support{suffix}.csv"), index=False)
        s = pd.read_csv(os.path.join(args.out, f"within_scale{suffix}.csv"))
        print(f"\n== {name}: {len(x)} recordings")
        print(s[s["subset"] == "reference"].round(3).to_string(index=False))
        print(con[con["family"] == "harvard"][["model", "target", "contrast", "diff", "std", "std_vs_plain",
                                               "std_vs_plain_lo", "std_vs_plain_hi"]].round(3).to_string(index=False))
        print(pd.read_csv(os.path.join(args.out, f"within_correlation{suffix}.csv")).round(3).to_string(index=False))
        print(track.round(3).to_string(index=False))
        print(rates[rates["readout"].isin(["plain", "within", "within_healthy", "trajectory"])].round(3).to_string(index=False))


# ------------------------------------------------------------------ stricter groups (Section 6)
def strict_sets(x: pd.DataFrame) -> tuple:
    """(targets, contrasts) of Section 6 on a frame with :func:`clinical_detail`: name -> mask.
    Codes are the patient's ICD-10 and ATC lists (ever recorded, not dated)."""
    icd, atc = x["icd_codes"].fillna("").astype(str), x["atc_codes"].fillna("").astype(str)
    code = lambda pattern: icd.str.contains(pattern, regex=True).to_numpy(bool)          # noqa: E731
    drug = lambda pattern: atc.str.contains(pattern, regex=True).to_numpy(bool)          # noqa: E731
    known = lambda c, v: (x[c].astype("boolean") == v).fillna(False).to_numpy(bool)      # noqa: E731
    g = group_masks(x)
    dem, stroke = g["dementia"], g["stroke"]
    other = np.logical_or.reduce([g[k] for k in ("stroke", "epilepsy", "clinical_seizure", "ms", "intracranial_and_spinal_tumors",
                                                 "movement_and_cerebellar_disorders") if k in g])
    n_codes = sum(code(p).astype(int) for p in (r"\bF03", r"\bG30", r"\bG31\.0", r"\bG31\.8", r"\bG31\.9"))
    anti, has_atc = drug(r"\bN06D"), (atc != "").to_numpy()
    mild = (g["headache_disorders"] | g["sleep_disorders"]) & ~dem & ~stroke
    ref = g["reference"]
    record = x["true_epilepsy"].notna().to_numpy()
    any_med = np.logical_or.reduce([known(c, True) for c in MED_FLAGS])
    no_med = np.logical_and.reduce([known(c, False) for c in MED_FLAGS])
    targets = {
        "dementia": dem,
        "Alzheimer's code": code(r"\bG30"),
        "frontotemporal code": code(r"\bG31\.0"),
        "unspecified dementia code only": dem & ~code(r"\bG30") & ~code(r"\bG31\.0"),
        "dementia, anti-dementia drug": dem & anti,
        "dementia, no anti-dementia drug": dem & has_atc & ~anti,
        "Alzheimer's code, anti-dementia drug": code(r"\bG30") & anti,
        "dementia, two or more codes": dem & (n_codes >= 2),
        "dementia, one code": dem & (n_codes == 1),
        "dementia, no other major diagnosis": dem & ~other,
        "anti-dementia drug, no dementia code": anti & ~dem,
        "other degenerative code, no dementia code": code(r"\bG31\.[89]") & ~dem,
        "memory-loss code, no dementia or degenerative code": code(r"\bR41\.3") & ~dem & ~code(r"\bG31"),
        "Parkinson's code": code(r"\bG20"),
        "Parkinson's code, no dementia": code(r"\bG20") & ~dem,
        "stroke": stroke,
        "deceased": known("deceased", True),
        "dementia, deceased": dem & known("deceased", True),
        "dementia, not deceased": dem & known("deceased", False),
        "reference, CNS-active drug on record": ref & any_med,
        "reference, no medication record": ref & ~any_med & ~no_med,
    }
    contrasts = {"headache or sleep": mild, "reference": ref, "strict reference": ref & record & no_med,
                 "not deceased": known("deceased", False)}
    age = x["age"].to_numpy(float)
    for name in ("Alzheimer's code", "dementia, anti-dementia drug"):
        for lo, hi in AGE_SPLITS:
            targets[f"{name} {sc.band_label(lo, hi)}"] = targets[name] & (age >= lo) & (age < hi)
    for c in MED_FLAGS[:4]:                                         # the classes with enough reference recordings
        name = c[len("med_"):]
        targets[f"reference, {name}"] = ref & known(c, True)
        contrasts[f"reference, no {name}"] = ref & known(c, False)
    return targets, contrasts


STRICT_PAIRS = {"deceased": ("not deceased",), "dementia, deceased": ("headache or sleep", "reference", "not deceased"),
                "reference, CNS-active drug on record": ("strict reference",),
                "reference, no medication record": ("strict reference",),
                **{f"reference, {c[len('med_'):]}": (f"reference, no {c[len('med_'):]}",) for c in MED_FLAGS[:4]}}


def strict(args):
    """Section 6: the Harvard gap with stricter dementia groups and a stricter healthy group."""
    from labram.eval import fm_compare as fc
    models = {fc.P4F: "P4F", fc.RV: "REVE", fc.PAIRF: "P4F + REVE"}
    pred = fc.cv_validation(min_age=18.0)[list(models)].rename(columns=models)
    x = cohort_frame(pred.index).join(pred, on="recording")
    x = clinical_detail(x[x["family"] == "harvard"].reset_index(drop=True))
    targets, contrasts = strict_sets(x)
    groups, cons = [], []
    for col in models.values():
        for name, ref in (("reference", contrasts["reference"]), ("strict reference", contrasts["strict reference"])):
            t = _drop_suppressed(hs.curve_adjusted_gap(x, col, {**targets, **contrasts}, ref, n_boot=args.n_boot))
            groups.append(t.assign(model=col, curve=name))
        for tn, t in targets.items():
            for cn in STRICT_PAIRS.get(tn, ("headache or sleep", "reference", "strict reference")):
                r = _drop_suppressed(hs.matched_contrast(x, col, t, contrasts[cn], n_boot=args.n_boot))
                cons.append(r.assign(model=col, target=tn, contrast=cn))
    groups, cons = pd.concat(groups, ignore_index=True), pd.concat(cons, ignore_index=True)
    groups.to_csv(os.path.join(args.out, "strict_groups.csv"), index=False)
    cons.to_csv(os.path.join(args.out, "strict_contrasts.csv"), index=False)
    lab = [sc.band_label(lo, hi) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
    support = []
    for name in ("reference", "strict reference"):
        r = x[contrasts[name]]
        t = (r.assign(band=pd.cut(r["age"], BANDS, right=False, labels=lab)).groupby("band", observed=False)
             .agg(n=("age", "size"), people=("subject", "nunique")).reset_index())
        t.loc[(t["n"] < hs.MIN_N) | (t["people"] < hs.MIN_SUBJECTS), ["n", "people"]] = np.nan       # small cells
        support.append(t.assign(group=name))
    pd.concat(support).to_csv(os.path.join(args.out, "strict_reference_support.csv"), index=False)
    raw = x[contrasts["reference"]]                                   # the gap as it is, before any curve
    raw = raw.assign(band=pd.cut(raw["age"], BANDS, right=False, labels=lab),
                     **{c: raw[c] - raw["age"] for c in models.values()})
    raw = (raw.groupby("band", observed=False)
           .agg(n=("age", "size"), people=("subject", "nunique"), **{c: (c, "mean") for c in models.values()}).reset_index())
    raw[(raw["n"] >= hs.MIN_N) & (raw["people"] >= hs.MIN_SUBJECTS)].to_csv(
        os.path.join(args.out, "strict_reference_gap.csv"), index=False)
    show = groups[(groups["model"] == "P4F") & (groups["curve"] == "reference")]
    print(show[["group", "n", "people", "age", "gap", "adj", "adj_lo", "adj_hi", "d"]].round(2).to_string(index=False))
    print(cons[cons["model"] == "P4F"][["target", "contrast", "n_target", "n_contrast", "covered", "diff", "diff_lo",
                                        "diff_hi"]].round(2).to_string(index=False))
    print(pd.concat(support).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "readouts", "correlation", "within", "strict"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--n-boot", type=int, default=1000)
        if name not in ("measure", "strict"):
            p.add_argument("--work", required=True, help="folder for per-recording values (outside git)")
        if name in ("readouts", "within"):
            p.add_argument("--features", required=True, help="folder of scripts/pooled_features.py")
            p.add_argument("--runs", nargs="+", default=[f"P4F_f{k}" for k in range(5)])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"measure": measure, "readouts": readouts, "correlation": correlation, "within": within,
     "strict": strict}[args.cmd](args)


if __name__ == "__main__":
    main()

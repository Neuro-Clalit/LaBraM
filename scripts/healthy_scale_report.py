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


def gap_correlation(x: pd.DataFrame, columns) -> pd.DataFrame:
    """Per source, the correlation of each read-out with the plain model's gap (Eq. (3.11)): the gap
    of an age read-out, or the value of a score, after a least-squares cubic of the age over the
    source's recordings has been taken out of both."""
    rows = []
    for family, f in x.groupby("family"):
        A = np.vander((f["age"].to_numpy(float) - 50.0) / 20.0, 4)
        v = np.column_stack([f[c].to_numpy(float) - (0.0 if c in SCORES else f["age"].to_numpy(float)) for c in columns])
        r = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        plain = r[:, list(columns).index("plain")]
        rows += [{"family": family, "readout": c, "n": len(f), "people": f["subject"].nunique(),
                  "r_plain": float(np.corrcoef(r[:, j], plain)[0, 1])} for j, c in enumerate(columns)]
    return pd.DataFrame(rows)


PAIRS = {(t, c) for t in ("dementia", "stroke", "dementia, no stroke", "stroke, no dementia")
         for c in ("headache or sleep", "any other patient", "reference")} | {("headache or sleep", "reference")}


def readout_tables(x: pd.DataFrame, out: str, suffix: str, n_boot: int):
    cols = list(READOUTS)
    scale_table(x, cols, n_boot).to_csv(os.path.join(out, f"readout_scale{suffix}.csv"), index=False)
    groups = pd.concat([group_table(x, cols, n_boot), group_table(x, list(SCORES), n_boot, subtract_age=False)],
                       ignore_index=True)
    groups.to_csv(os.path.join(out, f"readout_groups{suffix}.csv"), index=False)
    con = standardised_contrasts(x, cols + list(SCORES), groups, n_boot, PAIRS)
    con.to_csv(os.path.join(out, f"readout_contrasts{suffix}.csv"), index=False)
    gap_correlation(x, cols + list(SCORES)).to_csv(os.path.join(out, f"readout_correlation{suffix}.csv"), index=False)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "readouts", "correlation"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--n-boot", type=int, default=1000)
        if name != "measure":
            p.add_argument("--work", required=True, help="folder for per-recording values (outside git)")
        if name == "readouts":
            p.add_argument("--features", required=True, help="folder of scripts/pooled_features.py")
            p.add_argument("--runs", nargs="+", default=[f"P4F_f{k}" for k in range(5)])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"measure": measure, "readouts": readouts, "correlation": correlation}[args.cmd](args)


if __name__ == "__main__":
    main()

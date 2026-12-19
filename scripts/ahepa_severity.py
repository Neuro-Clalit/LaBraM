#!/usr/bin/env python
"""Does the brain-age gap grow with the severity of a diagnosed dementia? (docs/ahepa_severity_check.md)

AHEPA (OpenNeuro ds004504, CC0) lists an MMSE score for each of its 36 patients with Alzheimer's disease, 23 with
frontotemporal dementia and 29 controls, one eyes-closed recording per person. For each model in ``--models`` and
the gap ``g = prediction - age`` this script writes, all by ordinary least squares with HC3 standard errors and
intervals from the t distribution:

``group_gap.csv``       a patient group against the cohort's own controls at the same age and sex,
                        ``g = b0 + b1 [patient] + b2 age + b3 male`` (b1; Eq. (7.1) of the onboarding doc);
``severity_slope.csv``  inside a patient group, the change of the gap per MMSE point lost,
                        ``g = c0 + c1 (30 - MMSE) + c2 age + c3 male (+ c4 [frontotemporal])`` (c1), the partial
                        Pearson and Spearman correlations of the two, and the smallest slope and correlation the
                        group could have shown with 80 % power;
``tiers.csv``           milder (MMSE >= 21) and more severe (MMSE <= 20) patients against the controls, and the
                        difference between the two tiers;
``step_or_slope.csv``   one model for everyone, ``g = b0 + b1 [patient] + c1 (30 - MMSE) + b2 age + b3 male``: the
                        patients' gap extrapolated to an MMSE of 30 (b1), the slope (c1), and the slope the
                        group gap would imply if it grew in proportion to the points lost;
``sensitivity.csv``     the primary model's slope without the three people below an MMSE of 10, and without
                        covariates;
``paired_*.csv``        the same quantities for the difference of two models' predictions on the same
                        people (the age cancels), e.g. healthy-trained against its random-draw control;
``marker_*.csv``        the same estimates for three classical measures of EEG slowing computed from the
                        recordings the models read (log theta / alpha power ratio, a wider slow / fast ratio,
                        the centre frequency of 4-13 Hz) and for the primary model's gap, each in units of the
                        controls' standard deviation: a comparison that says whether the recordings carry
                        severity at all;
``gap_marker.csv``      partial correlation of each model's gap with that marker;
``cohort.csv``, ``levels.csv``  the groups, and each model's error and mean gap per group.

With ``--class-probs`` (the output of ``eval_age_by_cohort.py --class-probs`` for runs with a pathology head) the
head's probability of an abnormal report and of dementia are treated the same way, as a diagnosis score = the
logit of the probability in units of the controls' standard deviation:

``score_auc.csv``       how well each measure separates a patient group from the controls (area under the ROC
                        curve, bootstrap interval over people): the two scores, the age gap of the same model
                        and of the primary model, and the theta / alpha ratio; ``score_auc_difference.csv`` =
                        the difference between two measures' areas on the same people;
``score_group_gap.csv``, ``score_severity_slope.csv``, ``score_tiers.csv``, ``score_step_or_slope.csv``
                        the estimates above with a score as the outcome;
``score_classes.csv``   every class of the head: mean probability per group and the area for patients against
                        controls;
``score_relations.csv`` partial correlation of each score with the model's own age gap and with the theta /
                        alpha ratio;
``score_adjusted.csv``  the patients' difference from the controls in one measure with another held fixed: a
                        score given the age gap and / or the theta / alpha ratio, the age gap given a score.

Nothing is fitted for the models: ages and scores only score.

    python scripts/ahepa_severity.py --cohort <cohort dir> --eval <eval json> --out docs/data/external_eval/ahepa/severity \\
        --figure docs/figures/ahepa_severity/gap_against_mmse.png --markdown <out>/tables.md
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import signal, stats

MODELS = ["P4ens", "P4Fens", "REVEens", "P4Fens+REVEens", "P4F_LN_L1_f0", "P4FR_LN_L1_f0", "P4FH_LN_L1_f0"]
PRIMARY = "P4Fens+REVEens"
LABEL = {"P4Fens+REVEens": "P4Fens + REVEens", "P4F_LN_L1_f0": "P4F fold 0", "P4FR_LN_L1_f0": "P4FR fold 0",
         "P4FH_LN_L1_f0": "P4FH fold 0", "P4FC_LN_L1_f0": "P4FC fold 0", "P4FCT_LN_L1_f0": "P4FCT fold 0"}
SCORES = {"status_abnormal": "abnormal-report score", "dementia": "dementia score"}   # class of the head -> name
N_BOOT = 2000
PAIRS = [("P4FH_LN_L1_f0", "P4FR_LN_L1_f0", "healthy-like − random draw (population)"),
         ("P4FR_LN_L1_f0", "P4F_LN_L1_f0", "random draw − all recordings (amount)"),
         ("P4FH_LN_L1_f0", "P4F_LN_L1_f0", "healthy-like − all recordings (total)"),
         ("REVEens", "P4Fens", "REVEens − P4Fens (encoder)")]
GROUPS = {"alzheimer": "Alzheimer's", "ftd": "frontotemporal", "patients": "all patients"}
MILD_FROM = 21                      # MMSE >= 21 = milder tier (NICE: mild 21-26, moderate 10-20, severe < 10)
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
MARKERS = {"theta_alpha": "ln(theta / alpha)", "slow_fast": "ln((delta + theta) / (alpha + beta))",
           "centre_freq": "centre frequency, 4–13 Hz"}
CENTRE_BAND = (4.0, 13.0)
TRIM_WINDOWS = 6                    # the 60 s the models skip at each end, in 10 s windows
COLOR = {"alzheimer": "#257de0", "ftd": "#f47230", "control": "#8a8a8a", "patients": "#333333"}
SHAPE = {"alzheimer": "o", "ftd": "s", "control": "^", "patients": "D"}
POWER = 0.80


# ----------------------------------------------------------------------------------------------- data
def cohort_frame(cohort: str, eval_json: str, models: list) -> pd.DataFrame:
    """One row per person: group, age, sex, MMSE, points lost and one prediction column per model."""
    manifest = json.load(open(os.path.join(cohort, "manifest.json")))
    d = pd.DataFrame(manifest["recordings"]).set_index("stem")
    d = d[d["sex"].isin(["M", "F"]) & d["age"].notna() & d["mmse"].notna()].copy()
    if d["subject"].duplicated().any():
        raise ValueError("one recording per person is assumed")
    d["group"] = d["clinical_group"]
    d["male"] = (d["sex"] == "M").astype(float)
    d["lost"] = 30.0 - d["mmse"].astype(float)
    res = json.load(open(eval_json))
    for model in models:
        pred = pd.Series(res[model]["splits"]["test"]["predictions"], dtype=float)
        if not d.index.isin(pred.index).all():
            raise ValueError(f"{model}: {int((~d.index.isin(pred.index)).sum())} recordings without a prediction")
        d[f"pred_{model}"] = pred.reindex(d.index)
    return d


def band_powers(x: np.ndarray, fs: float) -> dict:
    """Band powers of one recording ``[samples, channels]`` and the power-weighted mean frequency of 4-13 Hz
    (``centre``): Welch (2 s Hann, half overlap), mean over channels."""
    x = x - x.mean(axis=1, keepdims=True)                         # common average reference, as the models apply
    freq, psd = signal.welch(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=0)
    psd = psd.mean(axis=1)
    out = {name: float(psd[(freq >= lo) & (freq < hi)].sum() * (freq[1] - freq[0])) for name, (lo, hi) in BANDS.items()}
    band = (freq >= CENTRE_BAND[0]) & (freq < CENTRE_BAND[1])
    out["centre"] = float((freq[band] * psd[band]).sum() / psd[band].sum())
    return out


def slowing_markers(cohort: str, stems: list, trim_windows: int = TRIM_WINDOWS) -> pd.DataFrame:
    """Eqs. (2.11)-(2.13): slow / fast power ratios and the centre frequency per recording, from the windows the models read."""
    manifest = json.load(open(os.path.join(cohort, "manifest.json")))
    fs, win = float(manifest["sample_rate"]), int(manifest["window_samples"])
    rows = {}
    for rec in manifest["recordings"]:
        if rec["stem"] not in stems:
            continue
        x = np.load(os.path.join(cohort, "recordings", rec["stem"] + ".npy"), mmap_mode="r")
        n = x.shape[0] // win
        if n - 2 * trim_windows < 1:
            raise ValueError(f"{rec['stem']}: no window left after the trims")
        keep = np.asarray(rec.get("channel_mask") or [True] * x.shape[1], bool)
        p = band_powers(np.asarray(x[trim_windows * win:(n - trim_windows) * win], np.float32)[:, keep], fs)
        rows[rec["stem"]] = {"theta_alpha": np.log(p["theta"] / p["alpha"]),
                             "slow_fast": np.log((p["delta"] + p["theta"]) / (p["alpha"] + p["beta"])),
                             "centre_freq": p["centre"]}
    return pd.DataFrame.from_dict(rows, orient="index")


# ----------------------------------------------------------------------------------------- estimators
def ols(y: np.ndarray, X: np.ndarray):
    """OLS coefficients and their HC3 covariance."""
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    lev = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    w = (resid / (1 - lev)) ** 2
    return beta, xtx_inv @ (X * w[:, None]).T @ X @ xtx_inv


def contrast(beta, cov, c, dof: int) -> dict:
    c = np.asarray(c, float)
    est, se = float(c @ beta), float(np.sqrt(c @ cov @ c))
    q = stats.t.ppf(0.975, dof)
    return {"est": est, "lo": est - q * se, "hi": est + q * se, "p": float(2 * stats.t.sf(abs(est / se), dof)), "se": se}


def _mask(d: pd.DataFrame, group: str) -> pd.Series:
    return d["group"] != "control" if group == "patients" else d["group"] == group


def _covariates(x: pd.DataFrame, group_term: bool) -> np.ndarray:
    cols = [np.ones(len(x)), (x["age"] - x["age"].mean()).to_numpy(float), x["male"].to_numpy(float)]
    if group_term:
        cols.append((x["group"] == "ftd").to_numpy(float))
    return np.column_stack(cols)


def group_gap(d: pd.DataFrame, y: pd.Series, group: str, given=()) -> dict:
    """Eq. (2.2): the group against the controls at the same age and sex; ``given`` = further measures held
    fixed as linear terms (Eq. (4.4))."""
    x = d[_mask(d, group) | (d["group"] == "control")]
    flag = (x["group"] != "control").to_numpy(float)
    X = np.column_stack([flag, _covariates(x, False)] + [g.loc[x.index].to_numpy(float) for g in given])
    beta, cov = ols(y.loc[x.index].to_numpy(float), X)
    out = contrast(beta, cov, np.eye(X.shape[1])[0], len(x) - X.shape[1])
    return {"n": int(flag.sum()), "controls": int((1 - flag).sum()), **out}


def _residual(v: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; NaN when one side does not vary (two models that differ by a constant)."""
    if min(a.std(), b.std()) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def severity_slope(d: pd.DataFrame, y: pd.Series, group: str, min_mmse: float = 0.0, adjust: bool = True) -> dict:
    """Eqs. (2.3)-(2.6): change of ``y`` per MMSE point lost inside a patient group, given age and sex."""
    x = d[_mask(d, group) & (d["mmse"] >= min_mmse)]
    Z = _covariates(x, group == "patients" and x["group"].nunique() > 1) if adjust else np.ones((len(x), 1))
    lost, yy = x["lost"].to_numpy(float), y.loc[x.index].to_numpy(float)
    X = np.column_stack([lost, Z])
    dof = len(x) - X.shape[1]
    beta, cov = ols(yy, X)
    out = contrast(beta, cov, np.eye(X.shape[1])[0], dof)
    r = _corr(_residual(yy, Z), _residual(lost, Z))
    rho = _corr(_residual(stats.rankdata(yy), Z), _residual(stats.rankdata(lost), Z))
    reach = stats.norm.ppf(0.975) + stats.norm.ppf(POWER)
    return {"n": len(x), **out, "partial_r": r, "partial_rho": rho,
            "detectable_slope": float((stats.t.ppf(0.975, dof) + stats.t.ppf(POWER, dof)) * out["se"]),
            "detectable_r": float(np.tanh(reach / np.sqrt(len(x) - (Z.shape[1] - 1) - 3)))}


def tier_gaps(d: pd.DataFrame, y: pd.Series, group: str) -> list:
    """Eq. (2.7): milder and more severe patients of a group against the controls, and their difference."""
    x = d[_mask(d, group) | (d["group"] == "control")]
    patient = (x["group"] != "control").to_numpy()
    mild = (patient & (x["mmse"] >= MILD_FROM).to_numpy()).astype(float)
    severe = (patient & (x["mmse"] < MILD_FROM).to_numpy()).astype(float)
    X = np.column_stack([mild, severe, _covariates(x, False)])
    beta, cov = ols(y.loc[x.index].to_numpy(float), X)
    dof = len(x) - X.shape[1]
    rows = [("milder − controls", [1, 0], int(mild.sum())), ("more severe − controls", [0, 1], int(severe.sum())),
            ("more severe − milder", [-1, 1], int(mild.sum() + severe.sum()))]
    return [{"contrast": name, "n": n, **contrast(beta, cov, c + [0] * (X.shape[1] - 2), dof)} for name, c, n in rows]


def step_or_slope(d: pd.DataFrame, y: pd.Series) -> dict:
    """Eqs. (2.8)-(2.9): a step at the diagnosis and a slope on the points lost in one model for everyone."""
    patient = (d["group"] != "control").to_numpy(float)
    X = np.column_stack([patient, d["lost"].to_numpy(float) * patient, _covariates(d, False)])
    beta, cov = ols(y.to_numpy(float), X)
    dof = len(d) - X.shape[1]
    step, slope = contrast(beta, cov, np.eye(X.shape[1])[0], dof), contrast(beta, cov, np.eye(X.shape[1])[1], dof)
    proportional = group_gap(d, y, "patients")["est"] / d.loc[patient > 0, "lost"].mean()
    return {"n": len(d), **{f"step_{k}": v for k, v in step.items()}, **{f"slope_{k}": v for k, v in slope.items()},
            "proportional_slope": float(proportional),
            "proportional_inside": bool(slope["lo"] <= proportional <= slope["hi"])}


def partial_corr(a: np.ndarray, b: np.ndarray, Z: np.ndarray) -> float:
    return _corr(_residual(a, Z), _residual(b, Z))


# --------------------------------------------------------------------------------------------- tables
def cohort_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in ["control", "alzheimer", "ftd", "patients"]:
        x = d[d["group"] == g] if g == "control" else d[_mask(d, g)]
        rows.append({"group": g, "n": len(x), "male": int(x["male"].sum()), "age_mean": x["age"].mean(),
                     "age_sd": x["age"].std(), "mmse_mean": x["mmse"].mean(), "mmse_sd": x["mmse"].std(),
                     "mmse_min": x["mmse"].min(), "mmse_max": x["mmse"].max(),
                     "milder": int((x["mmse"] >= MILD_FROM).sum()) if g != "control" else 0,
                     "more_severe": int((x["mmse"] < MILD_FROM).sum())})
    return pd.DataFrame(rows)


def level_table(d: pd.DataFrame, models: list) -> pd.DataFrame:
    rows = []
    for model in models:
        gap = d[f"pred_{model}"] - d["age"]
        for g in ["control", "alzheimer", "ftd"]:
            x = gap[d["group"] == g]
            rows.append({"model": model, "group": g, "n": len(x), "mae": x.abs().mean(), "gap_mean": x.mean(),
                         "gap_sd": x.std()})
    return pd.DataFrame(rows)


def analyse(d: pd.DataFrame, outcomes: dict, key: str) -> dict:
    """The three estimates for each outcome column: ``{name: series}`` -> group gaps, slopes, tiers."""
    gaps, slopes, tiers, joint = [], [], [], []
    for name, y in outcomes.items():
        joint.append({key: name, **step_or_slope(d, y)})
        for g in GROUPS:
            gaps.append({key: name, "group": g, **group_gap(d, y, g)})
            slopes.append({key: name, "group": g, **severity_slope(d, y, g)})
        for g in ["patients", "alzheimer"]:
            tiers += [{key: name, "group": g, **row} for row in tier_gaps(d, y, g)]
    return {"group_gap": pd.DataFrame(gaps), "severity_slope": pd.DataFrame(slopes), "tiers": pd.DataFrame(tiers),
            "step_or_slope": pd.DataFrame(joint)}


def sensitivity_table(d: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """The slope of Eq. (2.3) for all patients under two changes of the analysis."""
    rows = [("as Eq. (2.3)", {}), ("without the people below an MMSE of 10", {"min_mmse": 10.0}),
            ("without age, sex and group", {"adjust": False})]
    return pd.DataFrame([{"variant": name, **severity_slope(d, y, "patients", **kw)} for name, kw in rows])


def standardise(d: pd.DataFrame, column: str) -> pd.Series:
    """Eq. (2.14): a marker in units of the controls' standard deviation, centred on the controls."""
    ref = d.loc[d["group"] == "control", column]
    return (d[column] - ref.mean()) / ref.std()


def gap_marker_table(d: pd.DataFrame, models: list) -> pd.DataFrame:
    """Partial correlation of the gap with a marker given age and sex (and the patient groups where there are two)."""
    rows = []
    for model in models:
        gap = (d[f"pred_{model}"] - d["age"])
        for marker in MARKERS:
            for g, x in [("controls", d[d["group"] == "control"]), ("patients", d[_mask(d, "patients")]), ("everyone", d)]:
                cols = [_covariates(x, g == "patients")]
                if g == "everyone":
                    cols.append(np.column_stack([(x["group"] == "alzheimer").to_numpy(float),
                                                 (x["group"] == "ftd").to_numpy(float)]))
                Z = np.column_stack(cols)
                r = partial_corr(gap.loc[x.index].to_numpy(float), x[marker].to_numpy(float), Z)
                dof = len(x) - Z.shape[1] - 1
                t = r * np.sqrt(dof / max(1 - r ** 2, 1e-12))
                rows.append({"model": model, "marker": marker, "set": g, "n": len(x), "partial_r": r,
                             "p": float(2 * stats.t.sf(abs(t), dof))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ diagnosis score
def class_probabilities(d: pd.DataFrame, class_json: str) -> dict:
    """``{model: (probabilities [person x class], age prediction)}`` of every run with class probabilities."""
    out = {}
    for model, res in json.load(open(class_json)).items():
        test = res["splits"]["test"]
        if "class_probs" not in test:
            continue
        names = [str(n).split("/")[-1] for n in res["class_names"]]
        prob = pd.DataFrame.from_dict(test["class_probs"], orient="index", columns=names)
        if not d.index.isin(prob.index).all():
            raise ValueError(f"{model}: {int((~d.index.isin(prob.index)).sum())} recordings without class probabilities")
        missing = [c for c in SCORES if c not in prob]
        if missing:
            raise ValueError(f"{model}: the head has no class {missing}")
        out[model] = (prob.reindex(d.index), pd.Series(test["predictions"], dtype=float).reindex(d.index))
    return out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """Eq. (4.3): the probability that a value of ``a`` exceeds a value of ``b``, ties counted half."""
    rank = stats.rankdata(np.concatenate([a, b]))
    return float((rank[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def auc_ci(d: pd.DataFrame, y: pd.Series, group: str, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Area for a patient group against the controls, with a percentile interval from resampled people."""
    a, b = y[_mask(d, group)].to_numpy(float), y[d["group"] == "control"].to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(a), "controls": len(b), "est": auc(a, b), "lo": float(lo), "hi": float(hi)}


def auc_difference(d: pd.DataFrame, y1: pd.Series, y2: pd.Series, group: str, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Area of ``y1`` minus area of ``y2`` on the same people; the interval resamples people, the same for both."""
    pat, con = np.flatnonzero(_mask(d, group).to_numpy()), np.flatnonzero((d["group"] == "control").to_numpy())
    v1, v2 = y1.to_numpy(float), y2.to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i, j = rng.choice(pat, len(pat)), rng.choice(con, len(con))
        boot.append(auc(v1[i], v1[j]) - auc(v2[i], v2[j]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(pat), "controls": len(con), "est": auc(v1[pat], v1[con]) - auc(v2[pat], v2[con]),
            "lo": float(lo), "hi": float(hi)}


def _partials(d: pd.DataFrame, a: pd.Series, b: pd.Series) -> list:
    """Partial correlation of two measures given age and sex inside the controls, and given age, sex and group
    inside the patients."""
    rows = []
    for name, x in [("controls", d[d["group"] == "control"]), ("patients", d[_mask(d, "patients")])]:
        Z = _covariates(x, name == "patients")
        r = partial_corr(a.loc[x.index].to_numpy(float), b.loc[x.index].to_numpy(float), Z)
        dof = len(x) - Z.shape[1] - 1
        t = r * np.sqrt(dof / max(1 - r ** 2, 1e-12))
        rows.append({"set": name, "n": len(x), "partial_r": r, "p": float(2 * stats.t.sf(abs(t), dof))})
    return rows


def build_scores(d: pd.DataFrame, class_json: str, primary: str = PRIMARY, n_boot: int = N_BOOT) -> dict:
    """Every ``score_*`` table; also adds the standardised scores to ``d`` as ``z_<class>_<model>``."""
    probs = class_probabilities(d, class_json)
    if not probs:
        raise ValueError(f"{class_json}: no run with class probabilities (eval_age_by_cohort.py --class-probs)")
    kinds, outcomes, classes, relations, adjusted, diffs = {}, {}, [], [], [], []
    z_theta = standardise(d, "theta_alpha")
    # the gap of a model without a pathology head: in the cascade the age head is given the class probabilities,
    # so a relation between a score and the same model's gap could be one of construction
    other_gap = {}
    if f"pred_{primary}" in d:
        other_gap[f"age gap of {_name(primary)}"] = d[f"pred_{primary}"] - d["age"]
        kinds.setdefault("age gap", {})[f"age gap, {_name(primary)}"] = d[f"pred_{primary}"] - d["age"]
    kinds.setdefault("slowing", {})[MARKERS["theta_alpha"]] = d["theta_alpha"]
    for model, (prob, pred) in probs.items():
        gap = pred - d["age"]
        kinds.setdefault("age gap", {})[f"age gap, {_name(model)}"] = gap
        raw = {cls: pd.Series(logit(prob[cls]), index=d.index) for cls in SCORES}     # Eq. (4.1)
        pairs = [(SCORES["status_abnormal"], raw["status_abnormal"], "own age gap", gap),
                 (SCORES["dementia"], raw["dementia"], "own age gap", gap),
                 (SCORES["status_abnormal"], raw["status_abnormal"], SCORES["dementia"], raw["dementia"]),
                 (SCORES["status_abnormal"], raw["status_abnormal"], MARKERS["theta_alpha"], d["theta_alpha"]),
                 (SCORES["dementia"], raw["dementia"], MARKERS["theta_alpha"], d["theta_alpha"])]
        diffs += [{"model": model, "first": a, "second": b, "group": g, **auc_difference(d, ya, yb, g, n_boot)}
                  for a, ya, b, yb in pairs for g in GROUPS]
        for cls, label in SCORES.items():
            score = raw[cls]
            kinds.setdefault(cls, {})[f"{label}, {_name(model)}"] = score
            d[f"z_{cls}_{model}"] = standardise(d.assign(score=score), "score")        # Eq. (4.2)
            outcomes[f"{label}, {_name(model)}"] = d[f"z_{cls}_{model}"]
            for other, series in [("own age gap", gap), *other_gap.items(), (MARKERS["theta_alpha"], d["theta_alpha"])]:
                relations += [{"model": model, "score": label, "with": other, **row} for row in _partials(d, score, series)]
        z_gap = standardise(d.assign(gap=gap), "gap")
        z = {cls: d[f"z_{cls}_{model}"] for cls in SCORES}
        cases = [(SCORES[cls], z[cls], "SD", given) for cls in SCORES
                 for given in [{}, {"own age gap": z_gap}, {MARKERS["theta_alpha"]: z_theta},
                               {"own age gap": z_gap, MARKERS["theta_alpha"]: z_theta}]]
        cases += [(name, y, "years", given) for name, y in [("age gap", gap), *other_gap.items()]
                  for given in [{}] + [{SCORES[cls]: z[cls]} for cls in SCORES]]
        for outcome, y, unit, given in cases:                                        # Eq. (4.4)
            adjusted += [{"model": model, "outcome": outcome, "unit": unit, "given": " + ".join(given) or "–",
                          "group": g, **group_gap(d, y, g, list(given.values()))} for g in GROUPS]
        for cls in prob:
            row = {"model": model, "class": cls}
            row.update({f"mean_{g}": float(prob.loc[d["group"] == g, cls].mean()) for g in ["control", "alzheimer", "ftd"]})
            classes.append({**row, **auc_ci(d, prob[cls], "patients", n_boot)})
    measures = {name: y for kind in ["age gap", "slowing", "dementia", "status_abnormal"]
                for name, y in kinds.get(kind, {}).items()}
    rows = [{"measure": name, "group": g, **auc_ci(d, y, g, n_boot)} for name, y in measures.items() for g in GROUPS]
    tables = {"score_auc": pd.DataFrame(rows), "score_auc_difference": pd.DataFrame(diffs),
              "score_classes": pd.DataFrame(classes),
              "score_relations": pd.DataFrame(relations), "score_adjusted": pd.DataFrame(adjusted)}
    tables.update({f"score_{k}": v for k, v in analyse(d, outcomes, "score").items()})
    return tables


def _auc_cell(row) -> str:
    return f"{row['est']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]"


def markdown_scores(tables: dict) -> str:
    out = []
    a = tables["score_auc"]
    out.append("score auc\n\n" + _md(
        ["measure", "Alzheimer's against controls", "frontotemporal against controls", "all patients against controls"],
        [[m] + [_auc_cell(a[(a["measure"] == m) & (a["group"] == g)].iloc[0]) for g in GROUPS]
         for m in a["measure"].unique()]))
    df = tables["score_auc_difference"]
    rows = []
    for (model, first, second), x in df.groupby(["model", "first", "second"], sort=False):
        x = x.set_index("group")
        rows.append([f"{first} − {second}, {_name(model)}"] + [_ci(x.loc[g]) for g in GROUPS])
    out.append("score auc difference\n\n" + _md(
        ["difference of two areas", "Alzheimer's against controls", "frontotemporal against controls",
         "all patients against controls"], rows))
    gg, ss, tt = tables["score_group_gap"], tables["score_severity_slope"], tables["score_tiers"]
    rows = []
    for score in gg["score"].unique():
        g, s = gg[gg["score"] == score].set_index("group"), ss[ss["score"] == score].set_index("group")
        t = tt[(tt["score"] == score) & (tt["group"] == "patients")].set_index("contrast")
        rows.append([score, _ci(g.loc["alzheimer"]), _ci(g.loc["ftd"]), _ci(s.loc["patients"], 3),
                     f"{s.loc['patients', 'partial_r']:+.2f}", _p(s.loc["patients", "p"]),
                     f"{s.loc['alzheimer', 'partial_r']:+.2f}", f"{s.loc['ftd', 'partial_r']:+.2f}",
                     _ci(t.loc["more severe − milder"])])
    out.append("score severity\n\n" + _md(
        ["score", "Alzheimer's − controls", "frontotemporal − controls", "slope per point lost, all patients",
         "r all patients", "p", "r Alzheimer's", "r frontotemporal", "more severe − milder"], rows))
    js = tables["score_step_or_slope"].set_index("score")
    out.append("score step or slope\n\n" + _md(
        ["score", "patients at an MMSE of 30 − controls", "slope per point lost", "slope if proportional", "inside"],
        [[m, _ci(js.loc[m], prefix="step_"), _ci(js.loc[m], 3, prefix="slope_"),
          f"{js.loc[m, 'proportional_slope']:+.3f}", "yes" if js.loc[m, "proportional_inside"] else "no"]
         for m in js.index]))
    c = tables["score_classes"]
    models = list(c["model"].unique())
    order = c[c["model"] == models[0]].sort_values("est", ascending=False)["class"]
    rows = []
    for cls in order:
        row = [cls.replace("_", " ")]
        for model in models:
            x = c[(c["model"] == model) & (c["class"] == cls)].iloc[0]
            row += [f"{x['mean_control']:.2f} / {x['mean_alzheimer']:.2f} / {x['mean_ftd']:.2f}", _auc_cell(x)]
        rows.append(row)
    out.append("score classes\n\n" + _md(
        ["class"] + [f"{h}, {_name(m)}" for m in models for h in ("mean probability", "area")], rows))
    adj = tables["score_adjusted"]
    adj = adj[adj["group"] == "patients"]
    rows, other = [], {}
    for (model, outcome, unit), x in adj.groupby(["model", "outcome", "unit"], sort=False):
        if outcome.startswith("age gap of "):          # another model's gap: one "–" row, then the scores of each run
            for _, g in x.iterrows():
                held = g["given"] if g["given"] == "–" else f"{g['given']}, {_name(model)}"
                other.setdefault((f"{outcome} ({unit})", held), [f"{outcome} ({unit})", held, _ci(g), _p(g["p"])])
            continue
        rows += [[f"{outcome}, {_name(model)} ({unit})", g["given"], _ci(g), _p(g["p"])] for _, g in x.iterrows()]
    rows += list(other.values())
    out.append("score adjusted\n\n" + _md(["measure", "held fixed", "all patients − controls", "p"], rows))
    r = tables["score_relations"]
    withs = list(r["with"].unique())
    rows = []
    for (model, score), x in r.groupby(["model", "score"], sort=False):
        x = x.set_index(["with", "set"])
        rows.append([f"{score}, {_name(model)}"] + [f"{x.loc[(w, s), 'partial_r']:+.2f} ({_p(x.loc[(w, s), 'p'])})"
                                                   for w in withs for s in ["controls", "patients"]])
    out.append("score relations\n\n" + _md(["score"] + [f"{w}, {s}" for w in withs for s in ["controls", "patients"]], rows))
    return re.sub(r"(?<![0-9A-Za-z])-(?=[0-9])", "−", "\n".join(out))


# ------------------------------------------------------------------------------------------- markdown
def _name(model: str) -> str:
    return LABEL.get(model, model)


def _ci(row, digits: int = 2, prefix: str = "") -> str:
    f = f"{{:+.{digits}f}}"
    return f"{f.format(row[prefix + 'est'])} [{f.format(row[prefix + 'lo'])}, {f.format(row[prefix + 'hi'])}]"


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _md(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def markdown(tables: dict, models: list) -> str:
    """Every table as Markdown, one block per name; ``tables["primary"]`` names the primary model."""
    out = []
    c = tables["cohort"]
    out.append("cohort\n\n" + _md(
        ["group", "people", "men", "age, mean (SD)", "MMSE, mean (SD)", "MMSE range", f"MMSE ≥ {MILD_FROM}",
         f"MMSE ≤ {MILD_FROM - 1}"],
        [[{"control": "controls", **GROUPS}[r.group], r.n, r.male, f"{r.age_mean:.1f} ({r.age_sd:.1f})",
          f"{r.mmse_mean:.1f} ({r.mmse_sd:.1f})", f"{r.mmse_min:.0f}–{r.mmse_max:.0f}",
          "–" if r.group == "control" else r.milder, "–" if r.group == "control" else r.more_severe]
         for r in c.itertuples()]))
    lv = tables["levels"]
    rows = []
    for model in models:
        x = lv[lv["model"] == model].set_index("group")
        rows.append([_name(model)] + [f"{x.loc[g, 'mae']:.2f}" for g in ["control", "alzheimer", "ftd"]]
                    + [f"{x.loc[g, 'gap_mean']:+.2f}" for g in ["control", "alzheimer", "ftd"]])
    out.append("levels\n\n" + _md(["model", "MAE controls", "MAE Alzheimer's", "MAE frontotemporal",
                                   "mean gap controls", "mean gap Alzheimer's", "mean gap frontotemporal"], rows))

    def wide(frame, key, names, value=_ci, extra=None):
        rows = []
        for name in names:
            x = frame[frame[key] == name].set_index("group")
            row = [_name(name)]
            for g in GROUPS:
                row.append(value(x.loc[g]))
                if extra:
                    row.append(extra(x.loc[g]))
            rows.append(row)
        return rows

    gg = tables["group_gap"]
    out.append("group gap\n\n" + _md(
        ["model", "Alzheimer's − controls", "p", "frontotemporal − controls", "p", "all patients − controls", "p"],
        wide(gg, "model", models, extra=lambda r: _p(r["p"]))))
    ss = tables["severity_slope"]
    out.append("severity slope\n\n" + _md(
        ["model", "Alzheimer's (n = 36)", "frontotemporal (n = 23)", "all patients (n = 59)"],
        wide(ss, "model", models)))
    rows = []
    for model in models:
        x = ss[ss["model"] == model].set_index("group")
        rows.append([_name(model)] + [f"{x.loc[g, k]:+.2f}" for g in GROUPS for k in ("partial_r", "partial_rho")]
                    + [_p(x.loc["patients", "p"]), f"{x.loc['patients', 'detectable_slope']:.2f}"])
    out.append("severity correlation\n\n" + _md(
        ["model", "r Alzheimer's", "ρ Alzheimer's", "r frontotemporal", "ρ frontotemporal", "r all patients",
         "ρ all patients", "p (slope, all patients)", "detectable slope, all patients"], rows))
    tt = tables["tiers"]
    rows = []
    for model in models:
        for g in ["patients", "alzheimer"]:
            x = tt[(tt["model"] == model) & (tt["group"] == g)].set_index("contrast")
            rows.append([_name(model), GROUPS[g]] + [_ci(x.loc[k]) for k in
                                                     ["milder − controls", "more severe − controls", "more severe − milder"]])
    out.append("tiers\n\n" + _md(["model", "patients", "milder − controls", "more severe − controls",
                                  "more severe − milder"], rows))
    js = tables["step_or_slope"].set_index("model")
    out.append("step or slope\n\n" + _md(
        ["model", "patients at an MMSE of 30 − controls", "slope per point lost", "slope if proportional", "inside"],
        [[_name(m), _ci(js.loc[m], prefix="step_"), _ci(js.loc[m], prefix="slope_"),
          f"{js.loc[m, 'proportional_slope']:+.2f}", "yes" if js.loc[m, "proportional_inside"] else "no"]
         for m in models]))
    out.append("sensitivity\n\n" + _md(
        ["variant", "people", "slope per point lost", "p", "partial r", "partial ρ", "detectable slope", "detectable r"],
        [[r["variant"], r["n"], _ci(r), _p(r["p"]), f"{r['partial_r']:+.2f}", f"{r['partial_rho']:+.2f}",
          f"{r['detectable_slope']:.2f}", f"{r['detectable_r']:.2f}"] for _, r in tables["sensitivity"].iterrows()]))
    pg, ps, pt = tables["paired_group_gap"], tables["paired_severity_slope"], tables["paired_tiers"]
    rows = []
    for pair in pg["pair"].unique():
        g, s = pg[pg["pair"] == pair].set_index("group"), ps[ps["pair"] == pair].set_index("group")
        t = pt[(pt["pair"] == pair) & (pt["group"] == "patients")].set_index("contrast")
        rows.append([pair, _ci(g.loc["alzheimer"]), _ci(g.loc["ftd"]), _ci(g.loc["patients"]),
                     _ci(s.loc["patients"]), _ci(t.loc["more severe − milder"])])
    out.append("paired\n\n" + _md(["difference of two models", "Alzheimer's − controls", "frontotemporal − controls",
                                   "all patients − controls", "slope per point lost, all patients",
                                   "more severe − milder"], rows))
    mg, ms, mt = tables["marker_group_gap"], tables["marker_severity_slope"], tables["marker_tiers"]
    rows, labels = [], {**MARKERS, "gap": f"brain-age gap, {_name(tables['primary'])}"}
    mj = tables["marker_step_or_slope"].set_index("marker")
    out.append("marker step or slope\n\n" + _md(
        ["measure", "patients at an MMSE of 30 − controls", "slope per point lost", "slope if proportional", "inside"],
        [[labels[m], _ci(mj.loc[m], prefix="step_"), _ci(mj.loc[m], 3, prefix="slope_"),
          f"{mj.loc[m, 'proportional_slope']:+.3f}", "yes" if mj.loc[m, "proportional_inside"] else "no"]
         for m in labels if m in mj.index]))
    for marker, label in labels.items():
        if marker not in set(mg["marker"]):
            continue
        g, s = mg[mg["marker"] == marker].set_index("group"), ms[ms["marker"] == marker].set_index("group")
        t = mt[(mt["marker"] == marker) & (mt["group"] == "patients")].set_index("contrast")
        rows.append([label, _ci(g.loc["alzheimer"]), _ci(g.loc["ftd"]), _ci(s.loc["patients"], 3),
                     f"{s.loc['patients', 'partial_r']:+.2f}", _p(s.loc["patients", "p"]),
                     f"{s.loc['alzheimer', 'partial_r']:+.2f}", f"{s.loc['ftd', 'partial_r']:+.2f}",
                     _ci(t.loc["more severe − milder"])])
    out.append("marker\n\n" + _md(["measure", "Alzheimer's − controls", "frontotemporal − controls",
                                   "slope per point lost, all patients", "r all patients", "p", "r Alzheimer's",
                                   "r frontotemporal", "more severe − milder"], rows))
    gm = tables["gap_marker"]
    rows = []
    for model in models:
        x = gm[(gm["model"] == model)].set_index(["marker", "set"])
        rows.append([_name(model)] + [f"{x.loc[(m, s), 'partial_r']:+.2f} ({_p(x.loc[(m, s), 'p'])})"
                                      for m in MARKERS for s in ["controls", "patients"]])
    out.append("gap and marker\n\n" + _md(["model"] + [f"{MARKERS[m]}, {s}" for m in MARKERS
                                                       for s in ["controls", "patients"]], rows))
    return re.sub(r"(?<![0-9A-Za-z])-(?=[0-9])", "−", "\n".join(out))      # a true minus sign before a number


# --------------------------------------------------------------------------------------------- figure
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b5b5")
    ax.tick_params(colors="#555555", labelsize=10)
    ax.grid(True, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _scatter(ax, d, y, slope, ylabel, unit):
    rng = np.random.default_rng(0)
    jitter = pd.Series(rng.uniform(-0.3, 0.3, len(d)), index=d.index)
    names = {"control": "controls", "alzheimer": "Alzheimer's", "ftd": "frontotemporal"}
    for g in ["control", "alzheimer", "ftd"]:
        x = d[d["group"] == g]
        ax.scatter(x["mmse"] + jitter.loc[x.index], y.loc[x.index], s=46, marker=SHAPE[g], color=COLOR[g],
                   edgecolor="white", linewidth=1.0, label=f"{names[g]} (n = {len(x)})", zorder=3)
    pat = d[d["group"] != "control"]
    grid = np.array([pat["mmse"].min(), pat["mmse"].max()])
    centre = y.loc[pat.index].mean() + slope["est"] * ((30 - grid) - pat["lost"].mean())
    ax.plot(grid, centre, color="#333333", linewidth=2, zorder=4, label="fit inside the patients, Eq. (2.3)")
    ax.axhline(y.loc[d["group"] == "control"].mean(), color=COLOR["control"], linewidth=1.2, linestyle=(0, (4, 3)),
               zorder=2, label="mean of the controls")
    text = f"slope {slope['est']:+.2f} {unit} per point lost [{slope['lo']:+.2f}, {slope['hi']:+.2f}]"
    ax.text(0.02, 0.04, text.replace("-", "−"), transform=ax.transAxes, fontsize=10, color="#333333")
    ax.set_xlabel("MMSE score (30 = unimpaired)", fontsize=11, color="#333333")
    ax.set_ylabel(ylabel, fontsize=11, color="#333333")
    _style(ax)


def figure_scatter(d, tables, primary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from labram.eval.age_plots import assert_max_columns, panel_labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ss, ms = tables["severity_slope"], tables["marker_severity_slope"]
    _scatter(axes[0], d, d[f"pred_{primary}"] - d["age"],
             ss[(ss["model"] == primary) & (ss["group"] == "patients")].iloc[0],
             "predicted age − age (years)", "y")
    axes[0].set_title(f"Brain-age gap, {_name(primary)}", fontsize=12, color="#222222")
    _scatter(axes[1], d, d["z_theta_alpha"], ms[(ms["marker"] == "theta_alpha") & (ms["group"] == "patients")].iloc[0],
             "ln(theta / alpha), SD of the controls", "SD")
    axes[1].set_title("EEG slowing, theta / alpha power ratio", fontsize=12, color="#222222")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, loc="lower center", ncol=5)
    panel_labels(list(axes))
    assert_max_columns(fig)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_forest(tables, models, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from labram.eval.age_plots import assert_max_columns, panel_labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 0.62 * len(models) + 2.2), sharey=True)
    names = {"alzheimer": "Alzheimer's", "ftd": "frontotemporal", "patients": "all patients"}
    for ax, frame, groups, xlabel in [
            (axes[0], tables["group_gap"], ["alzheimer", "ftd"], "gap against the controls, Eq. (2.2) (years)"),
            (axes[1], tables["severity_slope"], ["patients", "alzheimer", "ftd"],
             "change of the gap per MMSE point lost, Eq. (2.3) (years)")]:
        step = 0.56 / max(len(groups) - 1, 1)
        for k, g in enumerate(groups):
            x = frame[frame["group"] == g].set_index("model").loc[models]
            yy = np.arange(len(models)) + (k - (len(groups) - 1) / 2) * step
            ax.hlines(yy, x["lo"], x["hi"], color=COLOR[g], linewidth=2, zorder=2)
            ax.scatter(x["est"], yy, s=52, marker=SHAPE[g], color=COLOR[g], edgecolor="white", linewidth=1.0,
                       zorder=3, label=names[g])
        ax.axvline(0, color="#777777", linewidth=1)
        ax.set_xlabel(xlabel, fontsize=11, color="#333333")
        ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3)
        _style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(models)), [_name(m) for m in models], fontsize=10.5, color="#222222")
    axes[0].invert_yaxis()
    axes[0].set_title("Patients against the controls", fontsize=12, color="#222222")
    axes[1].set_title("Relation to severity inside the patients", fontsize=12, color="#222222")
    fig.tight_layout()
    panel_labels(list(axes))
    assert_max_columns(fig)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_scores(d, tables, model, path):
    """The two diagnosis scores of ``model`` against the MMSE score, as Figure 3.2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from labram.eval.age_plots import assert_max_columns, panel_labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ss = tables["score_severity_slope"]
    for ax, (cls, label) in zip(axes, SCORES.items()):
        slope = ss[(ss["score"] == f"{label}, {_name(model)}") & (ss["group"] == "patients")].iloc[0]
        _scatter(ax, d, d[f"z_{cls}_{model}"], slope, f"{label}, SD of the controls", "SD")
        ax.set_title(f"{label[0].upper()}{label[1:]}, {_name(model)}", fontsize=12, color="#222222")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, loc="lower center", ncol=5)
    panel_labels(list(axes))
    assert_max_columns(fig)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_auc(tables, path):
    """Area under the ROC curve of every measure, Alzheimer's and frontotemporal dementia against the controls."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from labram.eval.age_plots import assert_max_columns

    a = tables["score_auc"]
    measures = list(a["measure"].unique())
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(measures) + 1.9))
    names = {"alzheimer": "Alzheimer's against controls", "ftd": "frontotemporal against controls"}
    for k, g in enumerate(names):
        x = a[a["group"] == g].set_index("measure").loc[measures]
        yy = np.arange(len(measures)) + (k - 0.5) * 0.3
        ax.hlines(yy, x["lo"], x["hi"], color=COLOR[g], linewidth=2, zorder=2)
        ax.scatter(x["est"], yy, s=52, marker=SHAPE[g], color=COLOR[g], edgecolor="white", linewidth=1.0, zorder=3,
                   label=names[g])
    ax.axvline(0.5, color="#777777", linewidth=1)
    ax.text(0.493, -0.62, "chance", fontsize=9.5, color="#555555", ha="right", va="center")
    ax.set_yticks(np.arange(len(measures)), measures, fontsize=10.5, color="#222222")
    ax.set_ylim(len(measures) - 0.4, -0.9)
    ax.set_xlim(0.25, 1.0)
    ax.set_xlabel("area under the ROC curve, Eq. (4.3)", fontsize=11, color="#333333")
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    assert_max_columns(fig)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def build(cohort: str, eval_json: str, models: list, pairs: list, trim_windows: int = TRIM_WINDOWS,
          primary: str = PRIMARY):
    d = cohort_frame(cohort, eval_json, sorted(set(models) | {m for a, b, _ in pairs for m in (a, b)}))
    d = d.join(slowing_markers(cohort, set(d.index), trim_windows))
    for marker in MARKERS:
        d[f"z_{marker}"] = standardise(d, marker)
    tables = {"cohort": cohort_table(d), "levels": level_table(d, models)}
    tables.update(analyse(d, {m: d[f"pred_{m}"] - d["age"] for m in models}, "model"))
    paired = analyse(d, {label: d[f"pred_{a}"] - d[f"pred_{b}"] for a, b, label in pairs}, "pair")
    tables.update({f"paired_{k}": v for k, v in paired.items()})
    outcomes = {m: d[f"z_{m}"] for m in MARKERS}
    if primary in models:                                       # the gap on the markers' scale, for comparison
        d["z_gap"] = standardise(d.assign(gap=d[f"pred_{primary}"] - d["age"]), "gap")
        outcomes["gap"] = d["z_gap"]
    marker = analyse(d, outcomes, "marker")
    tables.update({f"marker_{k}": v for k, v in marker.items()})
    tables["gap_marker"] = gap_marker_table(d, models)
    if primary in models:
        tables["sensitivity"] = sensitivity_table(d, d[f"pred_{primary}"] - d["age"])
    return d, tables


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--primary", default=PRIMARY)
    ap.add_argument("--trim-windows", type=int, default=TRIM_WINDOWS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", help="PNG of the gap and the slowing marker against MMSE; a forest plot goes next to it")
    ap.add_argument("--markdown")
    ap.add_argument("--class-probs", help="eval_age_by_cohort.py --class-probs output of the runs with a pathology "
                                          "head: adds the score_* tables and two figures")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    have = set(json.load(open(args.eval)))
    pairs = [p for p in PAIRS if p[0] in have and p[1] in have]
    if args.primary not in args.models:
        raise SystemExit(f"--primary {args.primary} must be one of --models")
    d, tables = build(args.cohort, args.eval, args.models, pairs, args.trim_windows, args.primary)
    scores = build_scores(d, args.class_probs, args.primary, args.n_boot) if args.class_probs else {}
    tables.update(scores)
    os.makedirs(args.out, exist_ok=True)
    for name, frame in tables.items():
        frame.round(4).to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    tables["primary"] = args.primary
    if args.figure:
        figure_scatter(d, tables, args.primary, args.figure)
        figure_forest(tables, args.models, os.path.join(os.path.dirname(args.figure), "gap_and_slope_per_model.png"))
    text = markdown(tables, args.models)
    if scores:
        text += "\n" + markdown_scores(scores)
        if args.figure:
            folder = os.path.dirname(args.figure)
            figure_scores(d, scores, scores["score_classes"]["model"].iloc[0], os.path.join(folder, "scores_against_mmse.png"))
            figure_auc(scores, os.path.join(folder, "auc_per_measure.png"))
    if args.markdown:
        open(args.markdown, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()

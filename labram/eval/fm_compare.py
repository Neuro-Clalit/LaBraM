"""LaBraM (P4 recipe, with and without handcrafted window features) against the fine-tuned CBraMod
and REVE models: data and statistics of ``notebooks/fm_encoder_summary.ipynb`` and
``docs/fm_encoder_summary.md``.

The report compares three 5-fold cross-validation ensembles (``REPORT``); each member is the model
of one fold of P4's 5-fold subject split at its best validation epoch:

* ``P4Fens (LaBraM)``   the mean of the 5 P4F_LN_L1 fold models (LaBraM-base, P4 recipe, with the
                        handcrafted window features of ``labram/layers/window_features.py`` joined
                        to every window's class token; ``P4F_CV``);
* ``REVEens``           the mean of the 5 RV5_L1 fold models (REVE-base, its authors' protocol;
                        ``REVE_CV``);
* ``P4Fens + REVEens``  the mean of the two ensembles (each encoder at equal weight).

Until 8 Dec 2026 the report's LaBraM ensemble was ``P4ens (LaBraM)``, the 5 P4_L1 fold models
without the features (``MAIN`` = P4ens, REVEens, P4ens + REVEens). Those columns are kept: the
report shows what the features add, and the feature studies (``scripts/feature_pair_compare.py``,
``feature_bias_compare.py``, ``ensemble_weights.py``) compare against them.

Ensembles exist only on recordings no member trained on: the test split and the external cohorts.
On the training cohort each fold model is scored on its own validation fold (``cv_validation``):
every train/val recording once, by the P4, the P4F and the REVE model that did not train on it
(out of fold), and ``P4F + REVE`` / ``P4 + REVE`` = the mean of two of those models (the fold-level
analogue of ``P4Fens + REVEens`` / ``P4ens + REVEens``).
Single fold models: ``P4F (LaBraM)`` = P4F_LN_L1 fold 0 (best epoch 15), ``P4 (LaBraM)`` = P4_L1
fold 0 (best epoch 15), ``CBraMod`` = CB5_L1 fold 0 (best epoch 12), ``REVE`` = RV5_L1 fold 0 (best
epoch 10) (``SINGLE``); all fold models are columns ``P4F f<k>`` / ``P4 f<k>`` / ``REVE f<k>`` of
``test_split`` and ``external`` (``cv_single`` pairs them fold by fold).

Sets: ``heldout`` = the adult recordings of the training cohort (Temple + Harvard) that no fold-0
model trained on, i.e. fold 0's validation fold and the test split; ``test`` = the test split
only; ``external`` = the adults of LEMON, Dortmund, TDBRAIN, SRM and CHBP (every window, no trims
for the short recordings, as ``scripts/external_runs/fm_external.sh``).

Age-bias correction (``corrected``): the linear fit of the gap on the real age, cross-fitted by
person within the test split and fitted on the whole adult test split for the external cohorts.

Data use: the Temple and Harvard recordings may only be shown as aggregates with small cells
suppressed (``MIN_N`` recordings, ``MIN_SUBJECTS`` subjects); per-recording points may only be
drawn for the open cohorts (``OPEN``, as ``scripts/rejection_scatter.py``).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COHORT = "/data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1"
EXT_ROOT = "/data/datasets/EEG-public"
EVAL = "/data/runs/heedb/fm_encoders/eval"              # foreign-encoder scores of the external cohorts
P4_EXT = "/data/runs/heedb/external_eval"               # P4 fold models on the external cohorts
P4_CV = "/data/runs/heedb/mil_phased_cv/P4_L1"
RUNS = {
    "P4 (LaBraM)": ("/data/runs/fm_probe/p4_f0_val_rescore.json#P4_L1_f0", "/data/runs/fm_probe/p4_f0_rescore.json#P4_L1_f0"),
    "CBraMod": ("/data/runs/heedb/fm_encoders/CB5_L1/fold_0/analysis/val_bag_weights_epoch12.parquet",
                "/data/runs/heedb/fm_encoders/CB5_L1/fold_0/analysis/test_bag_weights_epoch12.parquet"),
    "REVE": ("/data/runs/heedb/fm_encoders/heedb_mil_RV5_L1_fold0_local_cv5/fold_0/analysis/val_bag_weights_epoch10.parquet",
             "/data/runs/heedb/fm_encoders/heedb_mil_RV5_L1_fold0_local_cv5/fold_0/analysis/test_bag_weights_epoch10.parquet"),
}
EXT_TAG = {"CBraMod": ("cb5", "CB5_L1_f0"), "REVE": ("rv5", "RV5_L1_f0")}
FM_RUNS = "/data/runs/heedb/fm_encoders"
# P4F_LN_L1 fold k (P4 + handcrafted window features, layer-normalised): run folder with
# train_state.json, analysis/val_bag_weights_epoch<best>.parquet (its validation fold) and
# eval/{own,<cohort>}.json (test split and external cohorts, scripts/mil_runs/eval_feature_folds.sh)
P4F_RUNS = "/data/runs/heedb/feature_candidates/runs"
P4F_CV = {k: f"{P4F_RUNS}/P4F_LN_L1" + (f"_f{k}" if k else "") for k in range(5)}
# RV5_L1 fold k: run folder, best validation epoch, tag of its external scores (key RV5_L1_f<k>)
REVE_CV = {
    0: (f"{FM_RUNS}/heedb_mil_RV5_L1_fold0_local_cv5/fold_0", 10, "rv5"),
    1: (f"{FM_RUNS}/heedb_mil_RV5_L1_fold1_local_cv5/fold_1", 13, "rv5_f1"),
    2: (f"{FM_RUNS}/RV5_L1_fold2_sm/fold_2", 11, "rv5_f2"),
    3: (f"{FM_RUNS}/RV5_L1_fold3_sm/fold_3", 11, "rv5_f3"),
    4: (f"{FM_RUNS}/heedb_mil_RV5_L1_fold4_local_cv5/fold_4", 13, "rv5_f4"),
}
FOLDS = tuple(REVE_CV)
EXTERNAL = {"lemon": "LEMON", "dortmund": "DORTMUND", "tdbrain": "TDBRAIN", "srm": "SRM", "chbp": "CHBP"}
OPEN = ("lemon", "dortmund", "chbp")
NAME = {"lemon": "LEMON", "dortmund": "Dortmund", "tdbrain": "TDBRAIN", "srm": "SRM", "chbp": "CHBP"}

P4, CB, RV = "P4 (LaBraM)", "CBraMod", "REVE"
P4ENS, REVEENS, BOTH = "P4ens (LaBraM)", "REVEens", "P4ens + REVEens"
PAIR = "P4 + REVE"                  # out of fold: the mean of the P4 and the REVE model of one fold
P4F, P4FENS, BOTHF = "P4F (LaBraM)", "P4Fens (LaBraM)", "P4Fens + REVEens"     # P4 + window features
PAIRF = "P4F + REVE"                # out of fold: the mean of the P4F and the REVE model of one fold
SINGLE = [P4, CB, RV, P4F]
MAIN = [P4ENS, REVEENS, BOTH]       # the report's ensembles until 8 Dec 2026 (LaBraM without the features)
REPORT = [P4FENS, REVEENS, BOTHF]   # the report's ensembles
# reference palette (dataviz skill), validated for all pairs of REPORT (CVD and normal vision); an
# encoder keeps its colour as single model and as ensemble; CBraMod appears only in tables
COLOR = {P4: "#00b894", RV: "#257de0", CB: "#6a4ce2", P4ENS: "#00b894", REVEENS: "#257de0", BOTH: "#f47230",
         P4F: "#00b894", P4FENS: "#00b894", BOTHF: "#f47230", PAIRF: "#f47230"}
STATUS_COLOR = {"normal": "#008a17", "unlabelled": "#6a4ce2", "abnormal": "#ec4647"}
GROUP_COLOR = {"reference": "#4d4d4d", "stroke": "#ee7fac", "epilepsy": "#008a17", "dementia": "#6a4ce2"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"
BANDS = [(18, 30, "18–29"), (30, 40, "30–39"), (40, 50, "40–49"), (50, 60, "50–59"), (60, 70, "60–69"),
         (70, 200, "70+")]          # as scripts/report_age_groups.py
MIN_N, MIN_SUBJECTS = 30, 10        # small-cell suppression (data use agreements)


# ------------------------------------------------------------------ data
def _scripts():
    path = os.path.join(REPO, "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)


def bag_predictions(path):
    """recording -> predicted age of a MIL run's bag-weight file (attention-weighted window predictions)."""
    w = pd.read_parquet(path, columns=["recording", "alpha", "window_pred"])
    return (w["alpha"] * w["window_pred"]).groupby(w["recording"]).sum()


def read_predictions(path, split):
    """recording -> predicted age (years): a bag-weight parquet, or ``file.json#RUN`` of
    ``scripts/eval_age_by_cohort.py`` (its ``split``)."""
    if "#" in path:
        file, run = path.split("#", 1)
        return pd.Series(json.load(open(file))[run]["splits"][split]["predictions"], dtype=float)
    return bag_predictions(path)


def heldout(min_age=18.0):
    """The adult held-out recordings of fold 0 (validation fold + test split) with the single
    models' predictions, and the pathology group names. Columns of the cohort table
    (``scripts/pathology_brain_age.py::load_cohort``): age, sex, subject, family (harvard /
    temple), label (normal / abnormal / unlabelled), reference, one 0/1 column per group."""
    _scripts()
    from pathology_brain_age import load_cohort
    cohort, groups = load_cohort(COHORT, "multitask_targets_v2.npz", min_age)
    parts = []
    for i, split in enumerate(("val", "test")):
        cols = {m: read_predictions(paths[i], split) for m, paths in RUNS.items()}
        cols[P4F] = _p4f_fold_val(0) if split == "val" else _p4f_fold_test(0)
        if set(cols[P4F].index) != set(cols[P4].index):
            raise ValueError(f"fold 0, {split}: P4F and P4 scored different recordings")
        part = pd.DataFrame(cols).dropna()
        parts.append(part.assign(split=split))
    pred = pd.concat(parts)
    if pred.index.has_duplicates:
        raise ValueError("a recording is in the validation fold and in the test split")
    cohort = cohort.drop(columns=[c for c in ("split",) if c in cohort])   # the cohort's own split column
    return cohort.join(pred, how="inner"), groups


# P4 fold models whose validation predictions at the best epoch were not saved during training,
# re-scored with scripts/eval_age_by_cohort.py --cv-fold (reproduces the logged validation MAE)
P4_VAL = {0: "/data/runs/fm_probe/p4_f0_val_rescore.json#P4_L1_f0",
          3: "/data/runs/fm_probe/p4_f3_rescore.json#P4_L1_f3"}


def _best_epoch(run_dir):
    return int(json.load(open(os.path.join(run_dir, "train_state.json")))["best_epoch"])


def _p4_fold_val(k):
    if k in P4_VAL:
        return read_predictions(P4_VAL[k], "val")
    d = os.path.join(P4_CV, f"fold_{k}", "cv", f"fold_{k}")
    return bag_predictions(os.path.join(d, "analysis", f"val_bag_weights_epoch{_best_epoch(d):02d}.parquet"))


def _reve_fold_val(k):
    run, epoch, _ = REVE_CV[k]
    return bag_predictions(os.path.join(run, "analysis", f"val_bag_weights_epoch{epoch:02d}.parquet"))


def _p4f_fold_val(k):
    d = P4F_CV[k]
    return bag_predictions(os.path.join(d, "analysis", f"val_bag_weights_epoch{_best_epoch(d):02d}.parquet"))


def _p4f_scores(k, name):
    """Recording -> predicted age of the P4F fold model in ``eval/<name>.json`` (one model per file)."""
    path = os.path.join(P4F_CV[k], "eval", f"{name}.json")
    res = json.load(open(path))
    if len(res) != 1:
        raise ValueError(f"{path}: expected one model, found {sorted(res)}")
    (_, model), = res.items()
    return pd.Series(model["splits"]["test"]["predictions"], dtype=float)


def _p4f_fold_test(k):
    return _p4f_scores(k, "own")


def cv_validation(min_age=0.0):
    """Out-of-fold predictions: every recording of the five validation folds with the P4, the P4F
    and the REVE model of its fold (each selected on that fold), the means ``PAIR`` (P4 and REVE)
    and ``PAIRF`` (P4F and REVE) and the fold number; cohort columns as ``heldout``. The models of
    a fold must have scored the same recordings."""
    _scripts()
    from pathology_brain_age import load_cohort
    cohort, _ = load_cohort(COHORT, "multitask_targets_v2.npz", min_age)
    parts = []
    for k in FOLDS:
        p4, rv, p4f = _p4_fold_val(k), _reve_fold_val(k), _p4f_fold_val(k)
        if set(p4.index) != set(rv.index) or set(p4f.index) != set(rv.index):
            raise ValueError(f"fold {k}: P4, P4F and REVE scored different validation recordings")
        parts.append(pd.DataFrame({P4: p4.reindex(rv.index), RV: rv, P4F: p4f.reindex(rv.index), "fold": k}))
    pred = pd.concat(parts)
    if pred.index.has_duplicates:
        raise ValueError("a recording is in two validation folds")
    cohort = cohort.drop(columns=[c for c in ("split",) if c in cohort])
    x = cohort.join(pred, how="inner")
    x[PAIR] = (x[P4] + x[RV]) / 2
    x[PAIRF] = (x[P4F] + x[RV]) / 2
    return x


def _p4_fold_test(k):
    import contextlib
    import io
    _scripts()
    from fm_external_compare import _p4_test_file
    with contextlib.redirect_stdout(io.StringIO()):       # its note on fold 3 (epoch 15) is stated in the report
        path = _p4_test_file(os.path.join(P4_CV, f"fold_{k}", "cv", f"fold_{k}"))
    if path is None:
        raise FileNotFoundError(f"P4 fold {k}: no test predictions")
    return bag_predictions(path)


def _reve_fold_test(k):
    run, epoch, _ = REVE_CV[k]
    return bag_predictions(os.path.join(run, "analysis", f"test_bag_weights_epoch{epoch:02d}.parquet"))


def _add_cv(x, p4_folds, reve_folds, p4f_folds):
    """The fold models as columns ``P4 f<k>`` / ``REVE f<k>`` / ``P4F f<k>`` and the ensembles built
    from them."""
    if p4_folds.isna().any().any() or reve_folds.isna().any().any() or p4f_folds.isna().any().any():
        raise ValueError("a fold model lacks a recording")
    for k in FOLDS:
        x[f"P4 f{k}"], x[f"REVE f{k}"], x[f"P4F f{k}"] = p4_folds[k], reve_folds[k], p4f_folds[k]
    x[P4ENS] = p4_folds.mean(axis=1)
    x[REVEENS] = reve_folds.mean(axis=1)
    x[BOTH] = (x[P4ENS] + x[REVEENS]) / 2
    x[P4FENS] = p4f_folds.mean(axis=1)
    x[BOTHF] = (x[P4FENS] + x[REVEENS]) / 2
    return x


def test_split(min_age=18.0):
    """The adult test recordings with the single models, the fold models and the ensembles."""
    x, groups = heldout(min_age)
    x = x[x["split"] == "test"].copy()
    p4 = pd.DataFrame({0: x[P4], **{k: _p4_fold_test(k).reindex(x.index) for k in FOLDS[1:]}})
    reve = pd.DataFrame({k: _reve_fold_test(k).reindex(x.index) for k in FOLDS})
    p4f = pd.DataFrame({k: _p4f_fold_test(k).reindex(x.index) for k in FOLDS})
    return _add_cv(x, p4, reve, p4f), groups


def _json_predictions(path, prefix):
    if not os.path.exists(path):
        return {}
    return {k: pd.Series(v["splits"]["test"]["predictions"], dtype=float)
            for k, v in json.load(open(path)).items() if k.startswith(prefix)}


def external(min_age=18.0):
    """The adults of the five external cohorts with every model (one row per recording)."""
    out = []
    for cohort, folder in EXTERNAL.items():
        meta = json.load(open(os.path.join(EXT_ROOT, folder, "cohorts", f"{cohort}_v1", "age_metadata.json")))["recordings"]
        folds = _json_predictions(os.path.join(P4_EXT, f"{cohort}_all_p34.json"), "P4_L1_f")
        folds.update(_json_predictions(os.path.join(P4_EXT, f"{cohort}_all_p4f3.json"), "P4_L1_f"))
        f = pd.DataFrame(folds)[sorted(folds)]
        x = pd.DataFrame(index=f.index)
        x["age"] = pd.Series({r: float(v["age"]) for r, v in meta.items() if v.get("age") is not None}).reindex(f.index)
        x["subject"] = [f"{cohort}:{meta[r].get('subject') or r}" for r in f.index]
        x["cohort"] = cohort
        x["label"] = [meta[r].get("label") if meta[r].get("label") in ("normal", "abnormal") else "unlabelled"
                      for r in f.index]
        x[P4] = f["P4_L1_f0"]
        for m, (tag, key) in EXT_TAG.items():
            x[m] = _json_predictions(os.path.join(EVAL, f"{cohort}_all_{tag}.json"), key)[key].reindex(f.index)
        p4 = pd.DataFrame({k: f[f"P4_L1_f{k}"] for k in FOLDS})
        reve = pd.DataFrame({k: _json_predictions(os.path.join(EVAL, f"{cohort}_all_{tag}.json"),
                                                  f"RV5_L1_f{k}")[f"RV5_L1_f{k}"].reindex(f.index)
                             for k, (_, _, tag) in REVE_CV.items()})
        p4f = pd.DataFrame({k: _p4f_scores(k, cohort).reindex(f.index) for k in FOLDS})
        x[P4F] = p4f[0]
        x = _add_cv(x, p4, reve, p4f)
        if x[SINGLE + MAIN + REPORT + ["age"]].isna().any().any():
            raise ValueError(f"{cohort}: the models were not scored on the same recordings")
        out.append(x[x["age"] >= min_age])
    return pd.concat(out)


# ------------------------------------------------------------ statistics
def paired_delta(err_a, err_b, clusters, n_boot=2000, seed=0):
    """MAE(a) - MAE(b) on the same recordings and a 95 % interval from a bootstrap over clusters
    (subjects: a patient's recordings are resampled together)."""
    d = np.abs(np.asarray(err_a, float)) - np.abs(np.asarray(err_b, float))
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s, n = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def cluster_mean(values, clusters):
    """Mean and its cluster-robust standard error (CR1; clusters = subjects)."""
    v = np.asarray(values, float)
    m = v.mean()
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=v - m)
    g = len(s)
    se = np.sqrt((s ** 2).sum() * g / max(g - 1, 1)) / len(v)
    return float(m), float(se)


def fmt_delta(d, lo, hi):
    sign = lambda v: f"{v:+.2f}".replace("-", "−")  # noqa: E731
    return f"{sign(d)} [{sign(lo)}, {sign(hi)}]"


def compare(sets, models, deltas=(), ref=P4, cluster="subject"):
    """One row per (name, frame) of ``sets``: n, subjects, the MAE of each model and, for each
    model in ``deltas``, its paired difference to ``ref`` (``Δ m``) with the 95 % subject-bootstrap
    interval (``Δ m lo`` / ``Δ m hi``). Rows below the small-cell limits are suppressed (NaN)."""
    rows = []
    for name, s in sets:
        row = {"": name, "n": len(s), "People": s[cluster].nunique()}
        if len(s) < MIN_N or row["People"] < MIN_SUBJECTS:
            rows.append({"": name})
            continue
        for m in models:
            row[m] = (s[m] - s["age"]).abs().mean()
        for m in deltas:
            row[f"Δ {m}"], row[f"Δ {m} lo"], row[f"Δ {m} hi"] = paired_delta(
                s[m] - s["age"], s[ref] - s["age"], s[cluster])
        rows.append(row)
    return pd.DataFrame(rows).set_index("")


def shown(df, deltas):
    """``compare`` output for display: each difference as 'Δ [lo, hi]', counts as integers."""
    out = df.copy()
    for m in deltas:
        out[f"Δ {m}"] = [fmt_delta(d, lo, hi) if pd.notna(d) else "–"
                         for d, lo, hi in zip(df[f"Δ {m}"], df[f"Δ {m} lo"], df[f"Δ {m} hi"])]
        out = out.drop(columns=[f"Δ {m} lo", f"Δ {m} hi"])
    for c in ("n", "People"):
        if c in out:
            out[c] = [f"{int(v):,}" if pd.notna(v) else "–" for v in out[c]]
    return out


def logged_val(run_dir):
    """Best validation MAE (years) a run logged on its own validation fold (``train_state.json``)."""
    return float(json.load(open(os.path.join(run_dir, "train_state.json")))["best_val"])


def rule(harvard, lemon, dortmund):
    """The decision rule (Section 2 of the report) on three (Δ, lo, hi): better on the Harvard test
    recordings, not worse on LEMON and Dortmund."""
    if harvard[2] >= 0:
        return "fails (Harvard)"
    worse = [name for name, d in (("LEMON", lemon), ("Dortmund", dortmund)) if d[1] > 0]
    return f"fails ({', '.join(worse)})" if worse else "passes"


def cv_single(test, ext, cluster="subject", model="REVE", ref="P4F"):
    """One row per fold: ``model`` fold k against ``ref`` fold k (``REVE``, ``P4F`` or ``P4``).
    Validation = the difference of their logged best validation MAEs (each fold's own recordings, no
    interval); the other columns are paired differences (Δ, lo, hi) with a 95 % people-bootstrap
    interval, and the decision rule."""
    run_dir = {"REVE": lambda k: REVE_CV[k][0], "P4F": lambda k: P4F_CV[k],
               "P4": lambda k: os.path.join(P4_CV, f"fold_{k}", "cv", f"fold_{k}")}
    sets = [("Test, Harvard", test[test["family"] == "harvard"]), ("Test, Temple", test[test["family"] == "temple"])]
    sets += [(NAME[c], ext[ext["cohort"] == c]) for c in ("lemon", "dortmund", "tdbrain")]
    rows = []
    for k in FOLDS:
        row = {"Fold": k, "Validation": logged_val(run_dir[model](k)) - logged_val(run_dir[ref](k))}
        for name, s in sets:
            row[name] = paired_delta(s[f"{model} f{k}"] - s["age"], s[f"{ref} f{k}"] - s["age"], s[cluster])
        row["Decision rule"] = rule(row["Test, Harvard"], row["LEMON"], row["Dortmund"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("Fold")


def band_sets(x):
    """(label, subset) for all ages and each age band of ``BANDS``."""
    return [("all ages", x)] + [(name, x[(x["age"] >= lo) & (x["age"] < hi)]) for lo, hi, name in BANDS]


def bias_curve(fit, model, degree=1):
    """Coefficients (highest power first) of the least-squares polynomial of the gap on the real age
    of ``model`` on ``fit`` (``np.polyfit``): degree 1 = the line (a, b) of report Eq. (2.5),
    degree 2 = the quadratic of Eq. (2.6)."""
    return np.polyfit(fit["age"], fit[model] - fit["age"], degree)


def bias_corrected(x, fit, models, degree=1, source=None):
    """``x`` with each model's prediction minus the polynomial of the gap on the real age fitted on
    ``fit`` (``bias_curve``; degree 1 is ``labram/eval/cv_compare.py::bias_correct``). ``source``
    maps a model to the column of ``fit`` that holds its predictions (default: the same column)."""
    out = x.copy()
    for m in models:
        q = bias_curve(fit, (source or {}).get(m, m), degree)
        out[m] = x[m] - np.polyval(q, x["age"])
    return out


# out of fold, each ensemble is represented by the fold models it averages (``cv_validation``)
OOF_SOURCE = {P4ENS: P4, REVEENS: RV, BOTH: PAIR, P4FENS: P4F, BOTHF: PAIRF}


def gemein(x, models, oof, degree=2, status=("normal",), source=None):
    """``x`` with the age-bias correction of Gemein et al. 2024 ("gap quad, normal"; report
    Eqs. (2.6), (2.7)): the quadratic of the gap on the real age, fitted on the out-of-fold
    predictions (``cv_validation``) of the recordings with a ``status`` report, subtracted from each
    prediction. An ensemble's curve is fitted on its fold models (``source``, default
    ``OOF_SOURCE``: ensemble -> column of ``oof``): every recording there is scored by the models of
    the fold that held it out, as the test split is by the ensemble.
    ``labram/eval/research_summary.py::bias_corrected_test`` is the same correction for the TUAB
    experiments."""
    fit = oof if status is None else oof[oof["label"].isin(status)]
    return bias_corrected(x, fit, models, degree, source or OOF_SOURCE)


def gap_line(x, model, ages=(25, 70)):
    """The set's own linear fit of the gap on the real age (``bias_fit``): slope, the fitted gap at
    each of ``ages`` and the spread of the gaps around the line (population standard deviation, the
    part of the gap no linear correction can change; report Eq. (4.3))."""
    a, b = bias_fit(x, model)
    g = x[model] - x["age"]
    out = {"slope": b, **{f"gap {y}": a + b * y for y in ages}}
    out["spread"] = float(np.std(g - (a + b * x["age"])))
    return out


def band_means(x, models, cluster="subject"):
    """Mean age, mean gap and its cluster-robust standard error per age band of ``BANDS`` and model
    (bands below the small-cell limits are left out)."""
    rows = []
    for lo, hi, name in BANDS:
        s = x[(x["age"] >= lo) & (x["age"] < hi)]
        if len(s) < MIN_N or s[cluster].nunique() < MIN_SUBJECTS:
            continue
        for m in models:
            mean, se = cluster_mean(s[m] - s["age"], s[cluster])
            rows.append({"band": name, "model": m, "age": s["age"].mean(), "gap": mean, "se": se, "n": len(s)})
    return pd.DataFrame(rows)


def bias_fit(x, model):
    """(a, b) of the OLS fit gap = a + b * age (years, years per year) of one model on ``x``."""
    b, a = np.polyfit(x["age"], x[model] - x["age"], 1)
    return float(a), float(b)


def corrected(x, models, fit=None, folds=5, cluster="subject", seed=0, degree=1, status=None):
    """``x`` with the age-bias correction of each model's prediction (report Eq. (2.5)). With
    ``fit`` the line is fitted there (the external cohorts: on the adult test split); without it,
    it is cross-fitted inside ``x`` by person: the people are dealt into ``folds`` parts and each
    part is corrected with the line fitted on the others, so no recording corrects itself.
    ``degree`` 2 fits a quadratic instead; ``status`` restricts the fit to recordings with those
    report labels (``("normal",)``)."""
    pick = (lambda f: f) if status is None else (lambda f: f[f["label"].isin(status)])
    if fit is not None:
        return bias_corrected(x, pick(fit), models, degree)
    people = x[cluster].unique()
    part = pd.Series(np.random.default_rng(seed).permutation(len(people)) % folds, index=people)
    k = part.reindex(x[cluster]).to_numpy()
    out = x.copy()
    for j in range(folds):
        out.loc[k == j, models] = bias_corrected(x[k == j], pick(x[k != j]), models, degree)[models]
    return out


def reference_fit_set(x):
    """Recordings of the quad-ref fit set (report Eq. (6.4)): the healthy reference group, recordings
    without an EEG report and recordings with headache / migraine, none of them in any other
    pathology group (a recording without a health record counts as in none)."""
    _scripts()
    from pathology_brain_age import LABEL
    other = [c for c in LABEL if c != "headache_disorders" and c in x]
    clean = x[other].fillna(0).sum(axis=1) == 0
    head = (x["headache_disorders"].fillna(0) == 1) if "headache_disorders" in x else False
    return ((x["reference"] == 1) | (x["label"] == "unlabelled") | head) & clean


def reference_corrected(x, models, degree=2, folds=5, cluster="subject", seed=0, by="family"):
    """quad-ref (report Eqs. (6.4), (6.5)): per source (column ``by``), each model's prediction minus
    the polynomial of the gap on the real age fitted on that source's fit-set recordings
    (``reference_fit_set``), cross-fitted by person as in ``corrected``: the people of a source are
    dealt into ``folds`` parts and each part is corrected with the curve fitted on the others."""
    out = x.copy()
    ref = reference_fit_set(x)
    for _, xs in x.groupby(by):
        people = xs[cluster].unique()
        part = pd.Series(np.random.default_rng(seed).permutation(len(people)) % folds, index=people)
        k = part.reindex(xs[cluster]).to_numpy()
        r = ref.loc[xs.index].to_numpy()
        for j in range(folds):
            out.loc[xs.index[k == j], models] = bias_corrected(xs[k == j], xs[(k != j) & r], models, degree)[models]
    return out


def reference_from_oof(x, models, oof, degree=2, by="family", source=None):
    """quad-ref for the ensembles on the test split (report Eqs. (6.4), (6.5)): per source (column
    ``by``), each prediction minus the polynomial of the gap on the real age fitted on the fit set
    (``reference_fit_set``) of that source's out-of-fold recordings ``oof``, scored by the
    ensemble's fold models (``source``, default ``OOF_SOURCE``), as ``gemein`` does for quad-norm.
    The test split is not part of ``oof``, so no cross-fitting is needed. ``by=None`` fits one curve
    on the fit sets of all sources together (the external cohorts, which belong to neither source)."""
    out = x.copy()
    fit = oof[reference_fit_set(oof)]
    source = source or OOF_SOURCE
    if by is None:
        return bias_corrected(x, fit, models, degree, source)
    for s, xs in x.groupby(by):
        out.loc[xs.index, models] = bias_corrected(xs, fit[fit[by] == s], models, degree, source)[models]
    return out


def report_corrections(test, ext, models, oof, source=None):
    """name -> (test split, external recordings) after each age-bias correction of the technical
    report's Tables 33 and 34, in its order: ``none``; ``lin-all`` (Eq. (2.5): the line of the gap on
    the real age, cross-fitted by person inside ``test`` and fitted on ``test`` for the external
    cohorts); ``quad-norm`` (``gemein``: a quadratic fitted on the out-of-fold normal reports);
    ``quad-norm-H`` (the same on Harvard's out-of-fold normal reports); ``quad-ref``
    (``reference_from_oof``: per source on the test split, one pooled curve for the external
    cohorts). ``source`` maps each of ``models`` to the column of ``oof`` holding its fold models."""
    harvard = oof[oof["family"] == "harvard"]
    return {"none": (test, ext),
            "lin-all": (corrected(test, models), corrected(ext, models, fit=test)),
            "quad-norm": (gemein(test, models, oof, source=source), gemein(ext, models, oof, source=source)),
            "quad-norm-H": (gemein(test, models, harvard, source=source),
                            gemein(ext, models, harvard, source=source)),
            "quad-ref": (reference_from_oof(test, models, oof, source=source),
                         reference_from_oof(ext, models, oof, by=None, source=source))}


def group_band_gap(x, groups, models, cluster="subject"):
    """Mean gap (years, Eq. (2.3)) and its cluster-robust standard error (Eq. (2.4)) of each model per
    group (``groups``: (name, boolean mask on ``x``)) and age band (all ages, then ``BANDS``); n,
    people and mean real age of the cell. Cells below the small-cell limits have NaN gaps."""
    rows = []
    for name, mask in groups:
        for band, b in band_sets(x[mask]):
            ok = len(b) >= MIN_N and b[cluster].nunique() >= MIN_SUBJECTS
            row = {"group": name, "band": band, "n": len(b), "people": b[cluster].nunique(),
                   "age": b["age"].mean() if len(b) else np.nan}
            for m in models:
                row[m], row[m + " se"] = cluster_mean(b[m] - b["age"], b[cluster]) if ok else (np.nan, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def ensemble_json(x, path, models=None):
    """Write the predictions of ``models`` on ``x`` (the test split) in the format of
    ``scripts/eval_age_by_cohort.py`` (``{run: {"splits": {"test": {"predictions": ...}}}}``) for
    ``scripts/fm_pathology_compare.py``; run names without spaces (``P4Fens``, ``REVEens``, ``Both``
    for the report's three; ``P4ens``, ``BothP4`` for the ensembles without the features)."""
    names = {P4FENS: "P4Fens", REVEENS: "REVEens", BOTHF: "Both", P4ENS: "P4ens", BOTH: "BothP4"}
    out = {names.get(m, m): {"splits": {"test": {"predictions": x[m].astype(float).to_dict()}}}
           for m in (models or REPORT)}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh)
    return path


BEST_WITHIN = 0.15      # years: an MAE this close to the best one of its comparison is shown in bold


def best_marks(df, groups=(), row_groups=(), pairs=(), digits=2, within=BEST_WITHIN):
    """Cells to mark in a table of MAEs (years), compared as displayed (rounded to ``digits``).

    ``groups``: lists of columns compared within each row; ``row_groups``: lists of index labels
    compared within each numeric column. A cell is bold when it is at most ``within`` years above the
    lowest MAE of its comparison (which needs at least two values). ``pairs``: (a, b) columns; in each
    row the lower of the two gets a star (none when they are equal). Returns two boolean frames
    shaped like ``df`` (bold, star); the index must be unique."""
    num = df.apply(pd.to_numeric, errors="coerce").round(digits)
    bold = pd.DataFrame(False, index=df.index, columns=df.columns)
    star = bold.copy()

    def near_best(v):
        ok = v.dropna()
        return v <= ok.min() + within + 1e-9 if len(ok) >= 2 else pd.Series(False, index=v.index)

    for cols in groups:
        cols = list(cols)
        bold[cols] = bold[cols] | num[cols].apply(near_best, axis=1)
    for rows in row_groups:
        rows = list(rows)
        for c in num.columns:
            bold.loc[rows, c] = bold.loc[rows, c] | near_best(num.loc[rows, c])
    for a, b in pairs:
        star[a] = star[a] | (num[a] < num[b])
        star[b] = star[b] | (num[b] < num[a])
    return bold, star


def md_table(df, index=True, digits=2):
    """A frame as a Markdown pipe table (numbers with ``digits`` decimals, NaN as an en dash)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{digits}f}".replace("-", "−")
        return str(v)
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join(([str(i)] if index else []) + [cell(v) for v in r.values]) + " |")
    return "\n".join(lines)


def band_table(x, models, deltas=(), ref=P4, cluster="subject"):
    """MAE per age band (and all ages): n, subjects, the MAE of each model and, for each model in
    ``deltas``, its paired difference to ``ref`` with a 95 % subject-bootstrap interval.
    Bands below the small-cell limits are suppressed."""
    rows = []
    for lo, hi, name in [(0, 200, "all ages")] + BANDS:
        s = x[(x["age"] >= lo) & (x["age"] < hi)]
        row = {"Age band": name, "n": len(s), "People": s[cluster].nunique()}
        if len(s) < MIN_N or row["People"] < MIN_SUBJECTS:
            rows.append({**row, "n": np.nan, "People": np.nan})
            continue
        for m in models:
            row[m] = (s[m] - s["age"]).abs().mean()
        for m in deltas:
            row[f"Δ {m}"] = fmt_delta(*paired_delta(s[m] - s["age"], s[ref] - s["age"], s[cluster]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("Age band")


def band_gap(x, models, cluster="subject"):
    """Mean gap (prediction - age) per age band with its cluster-robust standard error."""
    rows = []
    for lo, hi, name in BANDS:
        s = x[(x["age"] >= lo) & (x["age"] < hi)]
        if len(s) < MIN_N or s[cluster].nunique() < MIN_SUBJECTS:
            continue
        for m in models:
            mean, se = cluster_mean(s[m] - s["age"], s[cluster])
            rows.append({"band": name, "model": m, "gap": mean, "se": se, "n": len(s)})
    return pd.DataFrame(rows)


def binned(x, model, width=5.0, lo=18.0, hi=95.0, cluster="subject"):
    """Per ``width``-year age bin: n, mean age, mean prediction, mean gap and its cluster-robust
    standard error. Bins below the small-cell limits are left out."""
    rows = []
    for a in np.arange(lo, hi, width):
        s = x[(x["age"] >= a) & (x["age"] < a + width)]
        if len(s) < MIN_N or s[cluster].nunique() < MIN_SUBJECTS:
            continue
        gap, se = cluster_mean(s[model] - s["age"], s[cluster])
        rows.append({"bin": a, "age": s["age"].mean(), "pred": s[model].mean(), "gap": gap, "se": se,
                     "n": len(s)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def style(ax, grid_axis="both"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def curve(ax, b, color, label, y="gap", band=True, lw=2.0, ls="-"):
    """A binned mean (``binned``) as a line with markers and its 95 % band."""
    if b.empty:
        return
    ax.plot(b["age"], b[y], color=color, lw=lw, ls=ls, marker="o", ms=4.5, label=label, zorder=3)
    if band and y == "gap":
        ax.fill_between(b["age"], b["gap"] - 1.96 * b["se"], b["gap"] + 1.96 * b["se"], color=color,
                        alpha=0.15, lw=0, zorder=2)


def density(ax, x, model, gridsize=40, extent=(15, 100, 15, 100), vmax=None):
    """Predicted against chronological age as a hexagon density; hexagons with fewer than
    ``MIN_SUBJECTS`` recordings are not drawn (small-cell suppression). ``vmax`` fixes the top of
    the (log) colour scale, so that several panels share one. Returns the collection."""
    hb = ax.hexbin(x["age"], x[model], gridsize=gridsize, extent=extent, mincnt=MIN_SUBJECTS, bins="log",
                   cmap="Greys", linewidths=0.2, zorder=1, vmin=MIN_SUBJECTS if vmax else None, vmax=vmax)
    ax.plot(extent[:2], extent[:2], color=INK, lw=1, ls=(0, (4, 3)), zorder=2)
    curve(ax, binned(x, model), COLOR[model], f"{model}: mean prediction", y="pred", band=False)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    return hb


def gap_boxes(ax, data, positions, color, label=None, width=0.22):
    """Horizontal box plots of gaps (years): box = quartiles, line = median, whiskers = 5th and
    95th percentiles, dot = mean. No single recordings are drawn (no outlier points). Returns a
    legend handle."""
    from matplotlib.patches import Patch
    bp = ax.boxplot(data, positions=positions, vert=False, widths=width, whis=(5, 95), showfliers=False,
                    patch_artist=True, manage_ticks=False, zorder=2)
    for box in bp["boxes"]:
        box.set(facecolor=color, alpha=0.35, edgecolor=color, linewidth=1.4)
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set(color=color, linewidth=1.4)
    for line in bp["medians"]:
        line.set(color=INK, linewidth=1.6)
    ax.scatter([np.mean(d) for d in data], positions, s=22, color="white", edgecolor=color, linewidth=1.4, zorder=3)
    return Patch(facecolor=color, alpha=0.6, edgecolor=color, label=label)

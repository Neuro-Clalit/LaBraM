"""P4F_LN_L1 5-fold ensemble (P4Fens) per age band and per set: as predicted, after the quadratic
age-bias correction, with rejection by confidence, and both (same tables as bias_reject.py).

* prediction: mean of the five fold models (fm_compare's P4Fens).
* quad: fm_compare.gemein for the ensemble: the quadratic of the gap on the real age fitted on the
  out-of-fold predictions of the normal-report recordings (all ages) of the five validation folds,
  each scored by its fold model (the report's quad-norm for P4Fens).
* reject: ensemble score = mean over the fold models of each model's attention-weighted window
  spread (scripts/rejection_scores.py's ensemble "spread"); theta chosen as in
  scripts/confidence_thresholds.py on the pooled out-of-fold validation recordings (each with its
  fold model's spread): lowest kept MAE with >= 83 % kept.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import numpy as np
import pandas as pd

import confidence_thresholds as ct
import feature_pair_compare as fpc
import tech_report_fm_tables as tr
from labram.eval import fm_compare as fc
from pathology_brain_age import load_cohort

OUT = os.environ.get("P4F_ABLATION_OUT", "/data/runs/heedb/p4f_ablation/view")
MIN_KEEP = 0.83
M = "ENS"


def spread(path):
    w = ct.load(path)
    return ct.recordings(w, np.ones(len(w), bool))


def win(k, cohort):
    d = fc.P4F_CV[k]
    name = "P4F_LN_L1" + (f"_f{k}" if k else "")
    return os.path.join(d, "eval", "windows", cohort, f"{name}_test.parquet")


def main():
    runs = {f"F{k}": os.path.join(fc.P4F_CV[k], "eval") for k in fc.FOLDS}
    test, ext = fpc.load(runs, sessions=False)
    for x in (test, ext):
        x[M] = x[list(runs)].mean(axis=1)
    if fc.P4FENS in test:
        print("check vs fm_compare P4Fens, max |diff| test:", float((test[M] - test[fc.P4FENS]).abs().max()))
    cohort, _ = load_cohort(fc.COHORT, "multitask_targets_v2.npz", 0.0)
    # out-of-fold validation: prediction + spread of the fold model
    oof = []
    for k in fc.FOLDS:
        d = fc.P4F_CV[k]
        v = spread(os.path.join(d, "analysis", f"val_bag_weights_epoch{fc._best_epoch(d):02d}.parquet"))
        oof.append(v.assign(fold=k))
    oof = pd.concat(oof)
    assert not oof.index.has_duplicates
    v = cohort[["label"]].join(oof[["pred", "age", "spread"]], how="inner")
    fit = v[v["label"] == "normal"].rename(columns={"pred": M})
    q = fc.bias_curve(fit, M, 2)
    va = v[v["age"] >= 18]
    theta, vmae, vshare = ct.choose_theta(va, "spread", MIN_KEEP)
    # ensemble spread on test / external = mean of the fold models' spreads
    s_t = pd.concat([spread(win(k, "own"))["spread"] for k in fc.FOLDS], axis=1).mean(axis=1)
    s_e = pd.concat([pd.concat([spread(win(k, c))["spread"] for c in fc.EXTERNAL]).groupby(level=0).first()
                     for k in fc.FOLDS], axis=1).mean(axis=1)
    if s_t.reindex(test.index).isna().any() or s_e.reindex(ext.index).isna().any():
        raise ValueError("recordings without windows")
    keep_t = (s_t.reindex(test.index) <= theta).to_numpy()
    keep_e = (s_e.reindex(ext.index) <= theta).to_numpy()
    corr_t, corr_e = test.copy(), ext.copy()
    corr_t[M] = test[M] - np.polyval(q, test["age"])
    corr_e[M] = ext[M] - np.polyval(q, ext["age"])
    info = {"model": "P4Fens", "fit_n": len(fit), "q2": q[0], "q1": q[1], "q0": q[2],
            "gap20": np.polyval(q, 20), "gap45": np.polyval(q, 45), "gap70": np.polyval(q, 70),
            "theta": theta, "val_n": len(va), "val_kept": vshare, "val_mae_kept": vmae,
            "val_mae_all": float((va["pred"] - va["age"]).abs().mean()),
            "test_kept": keep_t.mean()}
    meta = fpc.session_meta()
    rows, srows = {}, {}
    for cond in ("none", "quad", "reject", "quad+reject"):
        t, e = (corr_t, corr_e) if "quad" in cond else (test, ext)
        if "reject" in cond:
            t, e = t[keep_t], e[keep_e]
        es = tr.sessions(e, [M], meta)
        units = [(rows, n, x) for n, x in tr.band_sets(t, es[es.cohort.isin(tr.FOUR)])]
        units += [(srows, n, x) for n, x in tr.sets(t, es)]
        for table, name, s in units:
            ok = len(s) >= fc.MIN_N and s["subject"].nunique() >= fc.MIN_SUBJECTS
            row = table.setdefault(name, {})
            if cond == "none":
                row["n"] = len(s)
                row["people"] = s["subject"].nunique()
            c = cond.replace("quad+reject", "quadrej")
            row[f"ENS_{c}"] = float((s[M] - s["age"]).abs().mean()) if ok else np.nan
            row[f"bias_ENS_{c}"] = float((s[M] - s["age"]).mean()) if ok else np.nan
            if "reject" in cond:
                row["kept_ENS"] = len(s) / row["n"]
    df = pd.DataFrame(rows).T
    df.insert(0, "set", [k.split("|")[0] for k in df.index])
    df.insert(1, "band", [k.split("|")[1].replace("all", "all ages") for k in df.index])
    df["set"] = df["set"].replace({"Temple + Harvard": "Hospital test split (Temple + Harvard)",
                                   "TDBRAIN, LEMON, Dortmund, SRM": "External cohorts pooled (TDBRAIN, LEMON, Dortmund, SRM)"})
    df["key"] = df["set"] + "|" + df["band"]
    df = df[["key"] + [c for c in df if c != "key"]]
    sd = pd.DataFrame(srows).T
    sd.index.name = "set"
    g = pd.read_csv(os.path.join(OUT, "ablation_by_group.csv"))[["set", "cohort", "subgroup", "kind"]]
    sd = g.merge(sd.reset_index(), on="set", how="left")
    for x in (df, sd):
        x["n"] = x["n"].astype(int)
        x["people"] = x["people"].astype(int)
    df.round(3).to_csv(os.path.join(OUT, "bias_reject_ens_view.csv"), index=False)
    sd.round(3).to_csv(os.path.join(OUT, "bias_reject_ens_sets_view.csv"), index=False)
    pd.DataFrame([info]).to_csv(os.path.join(OUT, "bias_reject_ens_fit.csv"), index=False)
    pd.set_option("display.width", 250)
    print(pd.Series(info).to_string())
    cols = ["n", "ENS_none", "ENS_quad", "ENS_reject", "ENS_quadrej", "kept_ENS",
            "bias_ENS_none", "bias_ENS_quad"]
    print(df.set_index("key")[cols].astype(float).round(2).to_string())
    print(sd.set_index("set")[cols].astype(float).round(2).to_string())


if __name__ == "__main__":
    main()

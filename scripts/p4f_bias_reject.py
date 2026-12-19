"""P4F_L1 vs P4F_LN_L1 (fold 0) per age band: as predicted, after a quadratic age-bias correction,
with recording rejection by confidence, and both.

* quad: Gemein et al.'s "gap quad, normal" (fm_compare.gemein / bias_corrected, degree 2) for one
  fold model: the quadratic of the gap on the real age fitted on the model's own validation-fold
  predictions of the normal-report recordings (all ages, as the report's quad-norm), subtracted from
  every test / external prediction (per recording, before sessions are averaged).
* reject: scripts/confidence_thresholds.py's recording score: attention-weighted spread of the window
  predictions s_r = sqrt(sum_i a_i (p_i - yhat_r)^2); a recording is rejected when s_r > theta;
  theta = lowest val MAE of the kept adult validation recordings among thresholds keeping >= 83 %
  of them (choose_theta). TDBRAIN / Dortmund: a session = mean of its kept files; dropped when all
  its files are rejected.
Report units (adults; sessions for TDBRAIN / Dortmund); small cells suppressed.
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

RUNS = {
    "P4F": dict(eval="/data/runs/heedb/mil_features/P4F_L1/cv/fold_0/eval", win="P4F_L1_f0_test.parquet",
                val="/data/runs/heedb/mil_features/P4F_L1/cv/fold_0/analysis/val_bag_weights_epoch15.parquet"),
    "P4F_LN": dict(eval="/data/runs/heedb/feature_candidates/runs/P4F_LN_L1/eval", win="P4F_LN_L1_test.parquet",
                   val="/data/runs/heedb/feature_candidates/runs/P4F_LN_L1/analysis/val_bag_weights_epoch15.parquet"),
}
OUT = os.environ.get("P4F_ABLATION_OUT", "/data/runs/heedb/p4f_ablation/view")
MIN_KEEP = 0.83


def spread(path):
    w = ct.load(path)
    return ct.recordings(w, np.ones(len(w), bool))


def main():
    test, ext = fpc.load({m: r["eval"] for m, r in RUNS.items()}, sessions=False)
    cohort, _ = load_cohort(fc.COHORT, "multitask_targets_v2.npz", 0.0)
    info = []
    corr_t, corr_e = test.copy(), ext.copy()
    keep_t, keep_e = {}, {}
    for m, r in RUNS.items():
        val = spread(r["val"])
        # quadratic of the gap on age, fitted on the model's own validation-fold normal reports
        v = cohort[["label"]].join(val[["pred", "age"]], how="inner")
        fit = v[v["label"] == "normal"].rename(columns={"pred": m})
        q = fc.bias_curve(fit, m, 2)
        corr_t[m] = test[m] - np.polyval(q, test["age"])
        corr_e[m] = ext[m] - np.polyval(q, ext["age"])
        # rejection threshold on the adult validation recordings
        va = val[val["age"] >= 18]
        theta, vmae, vshare = ct.choose_theta(va, "spread", MIN_KEEP)
        s_t = spread(os.path.join(r["eval"], "windows", "own", r["win"]))["spread"]
        s_e = pd.concat([spread(os.path.join(r["eval"], "windows", c, r["win"]))["spread"] for c in fc.EXTERNAL])
        s_e = s_e.groupby(level=0).first()
        keep_t[m] = (s_t.reindex(test.index) <= theta).to_numpy()
        keep_e[m] = (s_e.reindex(ext.index) <= theta).to_numpy()
        if np.isnan(s_t.reindex(test.index)).any() or np.isnan(s_e.reindex(ext.index)).any():
            raise ValueError(f"{m}: recordings without windows")
        info.append({"model": m, "fit_n": len(fit), "q2": q[0], "q1": q[1], "q0": q[2],
                     "gap20": np.polyval(q, 20), "gap45": np.polyval(q, 45), "gap70": np.polyval(q, 70),
                     "theta": theta, "val_n": len(va), "val_kept": vshare, "val_mae_kept": vmae,
                     "val_mae_all": float((va["pred"] - va["age"]).abs().mean())})
    meta = fpc.session_meta()
    rows, srows = {}, {}
    for cond in ("none", "quad", "reject", "quad+reject"):
        t0, e0 = (corr_t, corr_e) if "quad" in cond else (test, ext)
        for m in RUNS:
            t, e = t0, e0
            if "reject" in cond:
                t, e = t0[keep_t[m]], e0[keep_e[m]]
            es = tr.sessions(e, [m], meta)
            units = [(rows, n, x) for n, x in tr.band_sets(t, es[es.cohort.isin(tr.FOUR)])]
            units += [(srows, n, x) for n, x in tr.sets(t, es)]
            for table, name, s in units:
                ok = len(s) >= fc.MIN_N and s["subject"].nunique() >= fc.MIN_SUBJECTS
                row = table.setdefault(name, {})
                if cond == "none":
                    row["n"] = len(s)
                    row["people"] = s["subject"].nunique()
                row[f"{m}|{cond}"] = float((s[m] - s["age"]).abs().mean()) if ok else np.nan
                row[f"bias {m}|{cond}"] = float((s[m] - s["age"]).mean()) if ok else np.nan
                if "reject" in cond:
                    row[f"kept {m}"] = len(s) / row["n"]
    df = pd.DataFrame(rows).T
    df.index.name = "key"
    df.insert(0, "set", [k.split("|")[0] for k in df.index])
    df.insert(1, "band", [k.split("|")[1].replace("all", "all ages") for k in df.index])
    df.to_csv(os.path.join(OUT, "bias_reject.csv"))
    sd = pd.DataFrame(srows).T
    sd.index.name = "set"
    sd.to_csv(os.path.join(OUT, "bias_reject_sets.csv"))
    print(sd.round(2).to_string())
    write_views(df, sd)
    pd.DataFrame(info).to_csv(os.path.join(OUT, "bias_reject_fit.csv"), index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(info).round(3).to_string())
    print(df.round(2).to_string())


def _safe(c):
    return c.replace("quad+reject", "quadrej").replace("bias ", "bias_").replace("kept ", "kept_").replace("|", "_")


def write_views(df, sd):
    """The column-safe files the dashboard and docs/data/p4f_ablation read:
    bias_reject_view.csv (age bands) and bias_reject_sets_view.csv (sets, in Table 2's order)."""
    b = df.rename(columns=_safe).copy()
    b["set"] = b["set"].replace({"Temple + Harvard": "Hospital test split (Temple + Harvard)",
                                 "TDBRAIN, LEMON, Dortmund, SRM": "External cohorts pooled (TDBRAIN, LEMON, Dortmund, SRM)"})
    b["key"] = b["set"] + "|" + b["band"]
    b = b[["key"] + [c for c in b if c != "key"]]
    g = pd.read_csv(os.path.join(OUT, "ablation_by_group.csv"))[["set", "cohort", "subgroup", "kind"]]
    s = g.merge(sd.rename(columns=_safe).reset_index(), on="set", how="left")
    for x in (b, s):
        x["n"] = x["n"].astype(int)
        x["people"] = x["people"].astype(int)
    b.round(3).to_csv(os.path.join(OUT, "bias_reject_view.csv"), index=False)
    s.round(3).to_csv(os.path.join(OUT, "bias_reject_sets_view.csv"), index=False)


if __name__ == "__main__":
    main()

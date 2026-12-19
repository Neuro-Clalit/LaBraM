#!/usr/bin/env python
"""MIPDB zero-shot brain age per model: all adults (18+) and adults without a diagnosis (dx_status 0).
MAE with a 95 % bootstrap interval over people, bias, Pearson r, R^2 about the subset's own mean,
the predict-the-subset-mean MAE, and the paired MAE difference against the P4F ensemble.

    python scripts/mipdb_models_table.py /data/runs/heedb/external_eval/mipdb_all_p4fmodels.json \\
        /data/datasets/EEG-public/MIPDB/cohorts/mipdb_v1/manifest.json docs/data/external_eval/tech_report/mipdb_models.csv

The predictions come from eval_age_by_cohort.py (every window, default trims, --pred-stats-from-log) for the
P4F_LN_L1 and RV5_L1 fold models, merged with the earlier MIPDB scores by ensemble_predictions.py."""
import json, sys
import numpy as np, pandas as pd
PRED, MAN = sys.argv[1], sys.argv[2]
MODELS = ["E2L", "P3ens", "P4ens", "P4Fens", "REVEens", "P4F+REVE"] + [f"P4F_LN_L1_f{k}" for k in range(5)] \
    + [f"RV5_L1_f{k}" for k in range(5)]
d = json.load(open(PRED))
meta = pd.DataFrame(json.load(open(MAN))["recordings"]).set_index("stem")
for m in MODELS:
    meta[m] = pd.Series(d[m]["splits"]["test"]["predictions"])
rng = np.random.default_rng(0)
def boot(x, B=4000):
    idx = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])
rows = []
for name, s in (("adults 18+", meta[meta.age >= 18]), ("adults 18+, no diagnosis", meta[(meta.age >= 18) & (meta.dx_status == 0)]),
                ("all ages 6-44", meta), ("children 6-17", meta[meta.age < 18])):
    y = s.age.to_numpy(float); base = np.abs(y - y.mean()).mean()
    ref = np.abs(s["P4Fens"].to_numpy() - y)
    for m in MODELS:
        p = s[m].to_numpy(float); e = np.abs(p - y)
        lo, hi = boot(e); dlo, dhi = boot(e - ref)
        rows.append({"set": name, "n": len(s), "people": s.subject.nunique(), "age_mean": y.mean(), "age_sd": y.std(),
                     "model": m, "mae": e.mean(), "mae_lo": lo, "mae_hi": hi, "bias": (p - y).mean(),
                     "r": np.corrcoef(p, y)[0, 1], "r2": 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                     "mae_predict_mean": base, "d_vs_P4Fens": (e - ref).mean(), "d_lo": dlo, "d_hi": dhi})
t = pd.DataFrame(rows)
t.to_csv(sys.argv[3], index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))

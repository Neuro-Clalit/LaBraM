"""Would the embeddings of a frozen pretrained encoder add to the fine-tuned fold models?

A check before any training run that feeds such embeddings to the model as one more window input.
It uses the cache of the frozen-encoder probe (``scripts/external_runs/fm_probe.sh``: fold 0 of P4's
split, per-channel mean patch tokens of every window) and three base models of fold 0: P4 (LaBraM),
REVE (``RV5_L1``, fine-tuned) and their mean. Everything is fitted on the probe's 5,000 validation
recordings (``recordings.json``: all in the validation fold of fold 0, which no fold model was trained
on; the cache keeps them in its ``train`` and ``val`` folders, a partition of its own) and scored on the
test split:

* ``recalibration only``  -- age ~ 1 + base prediction (the control: any stacking also recalibrates);
* ``+ probe age``         -- age ~ 1 + base + the age the frozen-encoder probe predicts (its ridge on the
  per-channel embedding was fitted on 20,000 training recordings, ``probe_pred_*.json``);
* ``+ embedding``         -- recalibration, then a ridge of what it leaves on the recording's pooled
  embedding (mean over channels and windows), penalty chosen over five folds of people.

``delta`` columns: change in test MAE against ``recalibration only``, paired, 95 % interval over people
(``fm_compare.paired_delta``). The cache files are read in pieces (a per-channel cache has ~10,000
columns; a memory map of it does not fit next to a training run).

    PYTHONPATH=$PWD .venv/bin/python scripts/frozen_encoder_stack.py --encoder REVE \\
        --out docs/data/fm_encoders/frozen_stack
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from labram.eval import fm_compare as fc

ROOT = "/data/runs/fm_probe/probe"
N_CHANNELS = 19
ALPHAS = np.logspace(0, 6, 13)


def pooled_embeddings(folder: str, keep=None, rows: int = 4096) -> pd.DataFrame:
    """Recording -> mean over its windows of the channel-averaged embedding (``h.npy`` of a cache folder,
    ``[windows, 19 * D]`` in channel blocks), read ``rows`` windows at a time and summed per recording, so
    neither the file nor a per-window copy is held. ``keep``: only these recordings."""
    names = pd.read_parquet(os.path.join(folder, "meta.parquet"), columns=["recording"])["recording"].to_numpy()
    code, uniq = pd.factorize(names)
    with open(os.path.join(folder, "h.npy"), "rb") as fh:
        major, _ = np.lib.format.read_magic(fh)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        (n, p), fortran, dtype = read_header(fh)
        if fortran or p % N_CHANNELS or n != len(names):
            raise ValueError(f"{folder}/h.npy: unexpected layout {(n, p)}")
        total = np.zeros((len(uniq), p // N_CHANNELS), np.float64)
        for i in range(0, n, rows):
            m = min(rows, n - i)
            block = np.fromfile(fh, dtype=dtype, count=m * p).reshape(m, N_CHANNELS, -1)
            np.add.at(total, code[i:i + m], block.astype(np.float32).mean(1))
    out = pd.DataFrame(total / np.bincount(code)[:, None], index=uniq)
    return out if keep is None else out[out.index.isin(keep)]


def probe_age(encoder: str, split: str) -> pd.Series:
    res = json.load(open(os.path.join(ROOT, f"probe_pred_{split}.json")))[f"{encoder}/mean"]
    return pd.Series(res["splits"]["test"]["predictions"], dtype=float)


def ridge(z, y, alpha):
    """Ridge with an unpenalised intercept; returns the predictor."""
    zm, ym = z.mean(0), y.mean()
    zc = z - zm
    beta = np.linalg.solve(zc.T @ zc + alpha * np.eye(z.shape[1]), zc.T @ (y - ym))
    return lambda q: (q - zm) @ beta + ym


def ols(frame, cols):
    a = np.c_[np.ones(len(frame)), frame[cols].to_numpy(float)]
    w = np.linalg.lstsq(a, frame["age"].to_numpy(float), rcond=None)[0]
    return (lambda d: np.c_[np.ones(len(d)), d[cols].to_numpy(float)] @ w), w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="REVE", help="cached frozen encoder (LaBraM, CBraMod, REVE)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    enc = args.encoder
    val = fc.cv_validation(min_age=18.0)
    val = val[val.fold == 0]
    test, _ = fc.test_split()
    main_dir = os.path.join(ROOT, "main", enc)
    probe_val = set(json.load(open(os.path.join(os.path.dirname(ROOT), "recordings.json")))["probe"]["val"])
    embedding = {"val": pd.concat([pooled_embeddings(os.path.join(main_dir, f), probe_val) for f in ("train", "val")]),
                 "test": pooled_embeddings(os.path.join(main_dir, "test"))}
    frames = {}
    for split, frame in (("val", val), ("test", test)):
        emb = embedding[split]
        emb.columns = [f"e{c}" for c in emb.columns]
        frames[split] = frame.join(emb, how="inner").join(probe_age(enc, split).rename("probe"), how="inner")
    val, test = frames["val"], frames["test"]
    ecols = [c for c in val.columns if str(c).startswith("e") and str(c)[1:].isdigit()]
    mu, sd = val[ecols].mean(), val[ecols].std() + 1e-9
    zv, zt = ((f[ecols] - mu) / sd for f in (val, test))
    zv, zt = zv.to_numpy(float), zt.to_numpy(float)
    print(f"{enc}: fitted on {len(val)} validation recordings of {val.subject.nunique()} people, "
          f"scored on {len(test)} test recordings; embedding of {len(ecols)} dimensions")
    print(f"probe alone: validation MAE {np.abs(val.probe - val.age).mean():.2f}, "
          f"test MAE {np.abs(test.probe - test.age).mean():.2f}")
    people = val.subject.to_numpy()
    rng = np.random.default_rng(0)
    fold_of = dict(zip(np.unique(people), rng.integers(0, 5, len(np.unique(people)))))
    fold = np.array([fold_of[p] for p in people])

    rows = []
    for name, vcol, tcols in (("P4 f0", fc.P4, ["P4 f0"]), ("REVE f0", fc.RV, ["REVE f0"]),
                              ("P4 f0 + REVE f0", fc.PAIR, ["P4 f0", "REVE f0"])):
        val["base"], test["base"] = val[vcol], test[tcols].mean(axis=1)
        recal, _ = ols(val, ["base"])
        stack, w = ols(val, ["base", "probe"])
        res = (val.age - recal(val)).to_numpy(float)          # what recalibration leaves

        def cv_mae(alpha):
            out = np.zeros(len(val))
            for k in range(5):
                out[fold == k] = ridge(zv[fold != k], res[fold != k], alpha)(zv[fold == k])
            return np.abs(res - out).mean()
        alpha = min(ALPHAS, key=cv_mae)
        emb = ridge(zv, res, alpha)
        err = {"as predicted": test.base - test.age, "recalibration only": recal(test) - test.age,
               "+ probe age": stack(test) - test.age, "+ embedding": recal(test) + emb(zt) - test.age}
        row = {"base": name, **{k: float(np.abs(v).mean()) for k, v in err.items()},
               "weight base": w[1], "weight probe": w[2], "alpha embedding": alpha,
               "r(base error, probe error)": float(np.corrcoef(err["as predicted"], test.probe - test.age)[0, 1])}
        for k in ("+ probe age", "+ embedding"):
            d, lo, hi = fc.paired_delta(err[k], err["recalibration only"], test.subject)
            row[f"delta {k}"], row[f"delta {k} lo"], row[f"delta {k} hi"] = d, lo, hi
            row[f"delta {k} [95 % CI]"] = fc.fmt_delta(d, lo, hi)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("base")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.drop(columns=[c for c in out if c.endswith((" lo", " hi"))]).round(3).T.to_string())
    out.to_csv(os.path.join(args.out, f"{enc}.csv"))
    print(f"\nwrote {args.out}/{enc}.csv")


if __name__ == "__main__":
    main()

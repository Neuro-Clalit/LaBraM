"""Age-gap covariance penalty (``mil.age_gap_weight``) on a fold model's cached window vectors.

Before a training run with the penalty: which weight moves the error-on-age slope, and what does it
do to the error per age group? The fold model's encoder is frozen (its window vectors are read from
``scripts/mil_cache.py --run P4=<fold dir>``) and only the bag part is retrained, the attention pool
and the linear head, with the fold model's bag settings (bags of 8 windows in training, the first
five minutes at evaluation, Huber loss on the z-scored age, entropy term 0.01) plus the penalty of
``labram/losses/regression.py::AgeGapCovariancePenalty`` at each weight. This is the part of the
model that can stretch the predictions; what the encoder would add in a training run is not seen.

Fit set: the probe's 20,000 training recordings of the fold (``scripts/fm_probe.py sample``), which
the fold model has fitted, as in a training run. The epoch is chosen on 2,000 of the probe's 5,000
validation recordings. Scored on the adult test recordings (``fm_compare.test_split``), mean
prediction of the seeds.

Every weight is also scored after a linear recalibration fitted on the validation recordings
(age = a + b * prediction, applied to the test predictions), so the table separates what the penalty
does beyond a stretch of the predictions that needs no training.

Rows of the output (one per weight, variant and age group): recordings, MAE, mean signed error, the
slope of the error on age (all ages only), and the paired change of the MAE against weight 0 of the
same variant with a 95 % interval over people (``fm_compare.paired_delta``).

    PYTHONPATH=$PWD .venv/bin/python scripts/age_gap_penalty_check.py \\
        --base /data/runs/fm_probe/p4_cache/P4 --recordings /data/runs/fm_probe/recordings.json \\
        --out docs/data/age_gap_penalty/head_check.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frozen_encoder_bag_check import K_EVAL, BagNet  # noqa: E402

from labram.eval import fm_compare as fc  # noqa: E402
from labram.layers.bag_pool import attention_entropy_gap  # noqa: E402
from labram.losses.regression import AgeGapCovariancePenalty  # noqa: E402


class Cache:
    """Cached window vectors of some cache folders: per recording the rows of its first ``K_EVAL``
    windows (-1 = absent) and its age."""

    def __init__(self, base, folders):
        metas, parts, n = [], [], 0
        for f in folders:
            m = pd.read_parquet(os.path.join(base, f, "meta.parquet"), columns=["recording", "window", "age"])
            m["row"] = np.arange(len(m)) + n
            n += len(m)
            metas.append(m)
            parts.append(np.load(os.path.join(base, f, "h.npy")).astype(np.float32))
        meta = pd.concat(metas, ignore_index=True).sort_values(["recording", "window"])
        meta["slot"] = meta.groupby("recording").cumcount()
        meta = meta[meta.slot < K_EVAL]
        self.recordings = meta.recording.drop_duplicates().to_numpy()
        index = pd.Series(np.arange(len(self.recordings)), self.recordings)
        self.rows = np.full((len(self.recordings), K_EVAL), -1, np.int64)
        self.rows[index[meta.recording].to_numpy(), meta.slot.to_numpy()] = meta.row.to_numpy()
        self.age = meta.groupby("recording").age.first().reindex(self.recordings).to_numpy(np.float32)
        self.h = torch.from_numpy(np.concatenate(parts))

    def subset(self, stems):
        index = pd.Series(np.arange(len(self.recordings)), self.recordings)
        return index.reindex(pd.Index(stems)).dropna().to_numpy(np.int64)

    def batch(self, idx, slots=None):
        rows = self.rows[idx]
        if slots is not None:
            rows = np.take_along_axis(rows, slots, 1)
        mask = torch.from_numpy(rows >= 0)
        return self.h[torch.from_numpy(np.where(rows >= 0, rows, 0))] * mask[..., None], mask


@torch.no_grad()
def predict(model, data: Cache, idx, stats, chunk=1024):
    """Predicted age (years) of recordings ``idx`` from their first ``K_EVAL`` windows."""
    model.eval()
    out = []
    for s in range(0, len(idx), chunk):
        h, mask = data.batch(idx[s:s + chunk])
        out.append(model(h, None, mask)[0])
    return torch.cat(out).numpy() * stats[1] + stats[0]


def train(data: Cache, fit_idx, sel_idx, stats, weight, seed, epochs, lr, weight_decay, momentum,
          bag_size=8, bags=32, entropy_weight=0.01, log=print):
    """Attention pool + linear head on the cached vectors: Huber + entropy term + ``weight`` x the
    age-gap penalty. Returns the model of the epoch with the lowest MAE on ``sel_idx`` and the
    running covariance (z units) at the end of each epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BagNet(data.h.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(fit_idx) / bags)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    y = torch.from_numpy((data.age - stats[0]) / stats[1])
    penalty = AgeGapCovariancePenalty(weight, momentum)
    best, covs = (math.inf, None, -1), []
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        perm = fit_idx[rng.permutation(len(fit_idx))]
        for s in range(0, len(perm), bags):
            b = perm[s:s + bags]
            score = rng.random((len(b), K_EVAL))
            score[data.rows[b] < 0] = -1.0                       # absent windows last
            h, mask = data.batch(b, np.argsort(-score, axis=1)[:, :bag_size])
            pred, alpha = model(h, None, mask)
            loss = (F.huber_loss(pred, y[b], delta=1.0) + entropy_weight * attention_entropy_gap(alpha, mask)
                    + penalty(pred, y[b])[0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        covs.append(penalty.covariance)
        mae = float(np.abs(predict(model, data, sel_idx, stats) - data.age[sel_idx]).mean())
        if mae < best[0]:
            best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
        log(f"      epoch {epoch}: selection MAE {mae:.3f}, running covariance {covs[-1]:+.4f} ({time.time() - t0:.0f} s)")
    model.load_state_dict(best[1])
    return model, best[0], best[2], covs


def slope(pred, age) -> float:
    """OLS slope of the error (prediction - age) on age, years per year."""
    return float(np.polyfit(age, pred - age, 1)[0])


def rows_of(weight, variant, pred, ref, frame) -> list:
    """One row per age group (and all ages) of the test recordings; ``ref`` = weight 0, same variant."""
    out = []
    for lo, hi, name in [(0, 200, "all")] + fc.BANDS:
        m = ((frame.age >= lo) & (frame.age < hi)).to_numpy()
        if m.sum() < fc.MIN_N or frame.subject[m].nunique() < fc.MIN_SUBJECTS:
            continue
        err = pred[m] - frame.age.to_numpy()[m]
        row = {"weight": weight, "variant": variant, "ages": name, "recordings": int(m.sum()),
               "MAE": float(np.abs(err).mean()), "signed error": float(err.mean()),
               "slope": slope(pred[m], frame.age.to_numpy()[m]) if name == "all" else np.nan}
        if ref is not None:
            d, a, b = fc.paired_delta(err, ref[m] - frame.age.to_numpy()[m], frame.subject[m])
            row.update({"delta": d, "delta lo": a, "delta hi": b, "delta [95 % CI]": fc.fmt_delta(d, a, b)})
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="cache of the fold model (mil_cache.py --run)")
    ap.add_argument("--recordings", required=True, help="the probe's sample (fm_probe.py sample)")
    ap.add_argument("--out", required=True, help="result table (csv)")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 5.0, 20.0])
    ap.add_argument("--momentum", type=float, default=0.99)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--select-max", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.weights[0] != 0:
        raise SystemExit("--weights must start with 0 (the reference)")
    torch.set_num_threads(args.threads)
    stats = json.load(open(os.path.join(args.base, "run.json")))["pred_stats"]     # the fold model's target stats
    probe = json.load(open(args.recordings))["probe"]
    pool, test = Cache(args.base, ("train", "val")), Cache(args.base, ("test",))
    frame, _ = fc.test_split()
    test_idx = test.subset(frame.index)
    frame = frame.loc[test.recordings[test_idx]]
    fit_idx, val_idx = pool.subset(probe["train"]), pool.subset(probe["val"])
    sel_idx = pool.subset(np.random.default_rng(0).permutation(probe["val"])[:args.select_max])
    print(f"{len(fit_idx)} recordings to fit, {len(sel_idx)} to choose the epoch, {len(val_idx)} to recalibrate, "
          f"{len(test_idx)} adult test recordings", flush=True)

    preds, rows, summary = {}, [], []
    for weight in args.weights:
        runs = []
        for seed in range(args.seeds):
            print(f"  weight {weight:g}, seed {seed}", flush=True)
            model, sel_mae, epoch, covs = train(pool, fit_idx, sel_idx, stats, weight, seed, args.epochs, args.lr,
                                                args.weight_decay, args.momentum, log=lambda s: print(s, flush=True))
            runs.append({"epoch": epoch, "cov": covs[epoch], "fit": predict(model, pool, fit_idx, stats),
                         "val": predict(model, pool, val_idx, stats), "test": predict(model, test, test_idx, stats)})
        fit, val, p = (np.mean([r[k] for r in runs], 0) for k in ("fit", "val", "test"))
        b, a = np.polyfit(val, pool.age[val_idx], 1)                 # age = a + b * prediction on validation
        preds[weight] = {"as predicted": p, "recalibrated": a + b * p}
        summary.append({"weight": weight, "best epochs": " ".join(str(r["epoch"]) for r in runs),
                        "running covariance (z)": float(np.mean([r["cov"] for r in runs])),
                        "slope, fit recordings": slope(fit, pool.age[fit_idx]),
                        "slope, validation": slope(val, pool.age[val_idx]),
                        "slope, test": slope(p, frame.age.to_numpy()),
                        "recalibration b": float(b), "recalibration a": float(a),
                        "MAE, fit recordings": float(np.abs(fit - pool.age[fit_idx]).mean()),
                        "MAE, validation": float(np.abs(val - pool.age[val_idx]).mean()),
                        "MAE, test": float(np.abs(p - frame.age).mean()),
                        "MAE, test, recalibrated": float(np.abs(a + b * p - frame.age).mean())})
        for variant, q in preds[weight].items():
            rows += rows_of(weight, variant, q, None if weight == 0 else preds[0.0][variant], frame)
    rows += rows_of(0.0, "fold model as trained", frame["P4 f0"].to_numpy(), None, frame)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    summary, table = pd.DataFrame(summary), pd.DataFrame(rows)
    print(summary.round(3).to_string(index=False))
    print(table.drop(columns=["delta lo", "delta hi"]).round(3).to_string(index=False))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)
    summary.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

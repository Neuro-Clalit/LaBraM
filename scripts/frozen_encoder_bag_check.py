"""Per-window check: do the window embeddings of a frozen pretrained encoder add to a fine-tuned
fold model inside its bag (attention pool + head) part?

``scripts/frozen_encoder_stack.py`` asks this with one vector per recording and a linear model. This
is the closer stand-in for a training run that feeds the embedding to the model as one more window
input, as the handcrafted features are fed (``mil.window_features``): the fold model's encoder is
frozen, its cached window vectors ``h_k`` and the frozen encoder's window embeddings ``g_k`` are read
from disk, and only the part the embedding would enter is trained, a projection of the standardised
embedding (linear -> layer norm -> dropout, as ``WindowFeatureBranch`` with ``feature_norm=layernorm``),
the gated attention pool and the linear head, with the bag settings of the fold model (bags of 8
windows in training, the first five minutes at evaluation, Huber loss on the z-scored age, entropy
term 0.01).

Inputs (same recordings and windows; rows are matched on recording and window):

* ``--base``    cache of the fold model, ``scripts/mil_cache.py --run P4=<fold dir>`` on the probe's
  recordings (``<base>/{train,val,test}/h.npy``, 200 values per window for P4);
* ``--frozen``  cache of the frozen encoder from ``scripts/external_runs/fm_probe.sh`` (per-channel mean
  patch tokens, 19 x D values per window);
* ``--recordings``  the probe's sample (``scripts/fm_probe.py sample``): 20,000 training and 5,000
  validation recordings of the fold, spread over the caches' ``train`` and ``val`` folders.

Variants: ``base`` (``h_k`` alone: the fold model's own bag part, retrained), ``+ mean``
(``g_k`` averaged over channels, D values), ``+ channels`` (all 19 x D values) and the control
``mean only`` (the projected channel-averaged embedding without ``h_k``: what the trained branch reads
out of the frozen encoder by itself).

Fit sets, which bracket a real training run:

* ``train``  the 20,000 training recordings, epoch chosen on 2,000 of the 5,000 validation recordings:
  what a training run sees, except that the fold model has already fitted these recordings, so little
  is left for a new input to explain (pessimistic);
* ``val``    the 5,000 validation recordings, which the fold model was not trained on (80 % of the
  people to fit, 20 % to choose the epoch): stacking per window (optimistic).

Scored on the adult test recordings (``fm_compare.test_split``); the change of a variant against
``base`` of the same fit set is paired, with a 95 % interval over people (``fm_compare.paired_delta``).
Runs on the CPU and reads the large per-channel cache row by row (held in memory only for the
recordings that choose the epoch, and for a small fit set), so it fits next to a training run.

    PYTHONPATH=$PWD .venv/bin/python scripts/frozen_encoder_bag_check.py \\
        --base /data/runs/fm_probe/p4_cache/P4 --frozen /data/runs/fm_probe/probe/main/REVE \\
        --recordings /data/runs/fm_probe/recordings.json --work /data/runs/fm_probe/bag_check \\
        --out docs/data/fm_encoders/frozen_stack/REVE_bag_check.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from labram.eval import fm_compare as fc
from labram.layers.bag_pool import attention_entropy_gap, build_bag_pool

N_CHANNELS = 19
K_EVAL = 30                      # windows of the first five minutes
VARIANTS = ("base", "+ mean", "+ channels", "mean only")


def npy_header(path):
    """(shape, dtype, offset of the data) of a C-ordered ``.npy`` file."""
    with open(path, "rb") as fh:
        major, _ = np.lib.format.read_magic(fh)
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(fh)
        if fortran:
            raise ValueError(f"{path}: Fortran order")
        return shape, dtype, fh.tell()


class DiskRows:
    """Rows of several ``[n, d]`` ``.npy`` files as one array, read by position (``os.pread``): the
    files are never mapped or held in memory."""

    def __init__(self, paths):
        self.parts, offsets = [], [0]
        for p in paths:
            shape, dtype, start = npy_header(p)
            self.parts.append((os.open(p, os.O_RDONLY), start, dtype, shape[1] * dtype.itemsize))
            offsets.append(offsets[-1] + shape[0])
            self.dim = shape[1]
        self.offsets = np.asarray(offsets)

    def take(self, rows, dtype=np.float32) -> np.ndarray:
        rows = np.asarray(rows, np.int64)
        out = np.empty((len(rows), self.dim), dtype)
        part = np.searchsorted(self.offsets, rows, side="right") - 1
        for i, (r, f) in enumerate(zip(rows, part)):
            fd, start, dtype, nbytes = self.parts[f]
            out[i] = np.frombuffer(os.pread(fd, nbytes, start + (r - self.offsets[f]) * nbytes), dtype)
        return out


class Preloaded:
    """Some rows of a :class:`DiskRows` held in memory as float16 (the rows used every epoch)."""

    def __init__(self, source: DiskRows, rows):
        self.rows, self.dim = np.unique(np.asarray(rows, np.int64)), source.dim
        self.array = source.take(self.rows, np.float16)

    def take(self, rows) -> np.ndarray:
        return self.array[np.searchsorted(self.rows, np.asarray(rows, np.int64))].astype(np.float32)


class RamRows:
    def __init__(self, array):
        self.array, self.dim = array, array.shape[1]

    def take(self, rows) -> np.ndarray:
        return self.array[np.asarray(rows, np.int64)].astype(np.float32, copy=False)


def channel_mean(path, out, rows=4096) -> np.ndarray:
    """``[n, 19 * D]`` per-channel embeddings averaged over channels -> ``[n, D]`` float16, read in
    pieces and kept in ``out`` for the next call."""
    if os.path.exists(out):
        return np.load(out)
    (n, p), dtype, start = npy_header(path)
    res = np.empty((n, p // N_CHANNELS), np.float16)
    with open(path, "rb") as fh:
        fh.seek(start)
        for i in range(0, n, rows):
            m = min(rows, n - i)
            block = np.fromfile(fh, dtype=dtype, count=m * p).reshape(m, N_CHANNELS, -1)
            res[i:i + m] = block.astype(np.float32).mean(1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out + ".tmp.npy", res)
    os.replace(out + ".tmp.npy", out)
    return res


class Windows:
    """The cached windows of some cache folders: per recording the rows of its first ``K_EVAL``
    windows in the fold model's cache (``rows_base``) and in the frozen encoder's (``rows_frozen``),
    global over the folders and matched on recording and window; its age; and the window inputs.
    The fold model's cache may hold fewer recordings than the frozen encoder's."""

    def __init__(self, base, frozen, folders, work, name):
        parts, n_base, n_frozen = [], 0, 0
        for f in folders:
            b = pd.read_parquet(os.path.join(base, f, "meta.parquet"), columns=["recording", "window", "age"])
            g = pd.read_parquet(os.path.join(frozen, f, "meta.parquet"), columns=["recording", "window"])
            b["row_base"] = np.arange(len(b)) + n_base
            g["row_frozen"] = np.arange(len(g)) + n_frozen
            n_base, n_frozen = n_base + len(b), n_frozen + len(g)
            m = b.merge(g, on=["recording", "window"], how="inner", validate="one_to_one")
            if len(m) != len(b):
                raise SystemExit(f"{f}: {len(b) - len(m)} windows of {base} are not in {frozen}")
            parts.append(m)
        meta = pd.concat(parts, ignore_index=True).sort_values(["recording", "window"])
        meta["slot"] = meta.groupby("recording").cumcount()
        meta = meta[meta.slot < K_EVAL]
        self.recordings = meta.recording.drop_duplicates().to_numpy()
        index = pd.Series(np.arange(len(self.recordings)), self.recordings)
        at = (index[meta.recording].to_numpy(), meta.slot.to_numpy())
        self.rows_base = np.full((len(self.recordings), K_EVAL), -1, np.int64)
        self.rows_frozen = np.full((len(self.recordings), K_EVAL), -1, np.int64)
        self.rows_base[at], self.rows_frozen[at] = meta.row_base.to_numpy(), meta.row_frozen.to_numpy()
        self.age = meta.groupby("recording").age.first().reindex(self.recordings).to_numpy(np.float32)
        self.h = RamRows(np.concatenate([np.load(os.path.join(base, f, "h.npy")) for f in folders]))
        self.inputs = {
            "+ mean": RamRows(np.concatenate([channel_mean(os.path.join(frozen, f, "h.npy"),
                                                           os.path.join(work, f"{name}_{f}_mean.npy"))
                                              for f in folders])),
            "+ channels": DiskRows([os.path.join(frozen, f, "h.npy") for f in folders]),
        }
        self.inputs["mean only"] = self.inputs["+ mean"]

    def subset(self, stems):
        """Positions of ``stems`` among the recordings (those cached)."""
        index = pd.Series(np.arange(len(self.recordings)), self.recordings)
        return index.reindex(pd.Index(stems)).dropna().to_numpy(np.int64)


class BagNet(nn.Module):
    """[h_k ; drop(LN(W z_k + b))] -> gated attention pool -> linear head (z-scored age).
    ``dim_h=0``: the projected input alone."""

    def __init__(self, dim_h, dim_g=0, feature_dim=64, attn_dim=128, dropout=0.1):
        super().__init__()
        self.proj, self.dim_h = None, dim_h
        if dim_g:
            self.proj = nn.Linear(dim_g, feature_dim)
            nn.init.normal_(self.proj.weight, std=dim_g ** -0.5)
            nn.init.zeros_(self.proj.bias)
            self.norm, self.drop = nn.LayerNorm(feature_dim), nn.Dropout(dropout)
        dim = dim_h + (feature_dim if dim_g else 0)
        self.pool = build_bag_pool("gated", dim, 0, score_input="h", attn_dim=attn_dim, branches=1,
                                   gated=False, dropout=dropout)
        self.head = nn.Linear(dim, 1)

    def forward(self, h, g, mask):
        if self.proj is not None:
            e = self.drop(self.norm(self.proj(g)))
            h = torch.cat([h, e], -1) if self.dim_h else e
        z, alpha, _ = self.pool(h, mask, None, None)
        return self.head(z).squeeze(-1), alpha


class Runner:
    """Trains and scores one variant; holds the window inputs and their standardisation."""

    def __init__(self, data: Windows, variant, fit_idx, stats, seed):
        self.data, self.variant, self.stats = data, variant, stats
        self.source = data.inputs.get(variant)
        rng = np.random.default_rng(seed)
        self.mu = self.sd = None
        if self.source is not None:               # standardise with (a sample of) the fit windows
            rows = data.rows_frozen[fit_idx]
            rows = rows[rows >= 0]
            sample = self.source.take(np.sort(rng.choice(rows, min(len(rows), 30000), replace=False)))
            self.mu = torch.from_numpy(sample.mean(0))
            self.sd = torch.from_numpy(sample.std(0, ddof=1)).clamp_min(1e-6)

    def batch(self, data: Windows, idx, slots=None, source=None):
        """Recordings ``idx`` (their window slots ``slots [B, k]``, default all) -> (h ``[B, k, d]``,
        standardised frozen input or None, mask). ``source``: the frozen input read from there."""
        rows_base, rows_frozen = data.rows_base[idx], data.rows_frozen[idx]
        if slots is not None:
            rows_base, rows_frozen = (np.take_along_axis(r, slots, 1) for r in (rows_base, rows_frozen))
        mask = rows_base >= 0

        def fill(source, rows):
            flat = rows[mask]
            order = np.argsort(flat, kind="stable")
            values = np.empty((len(flat), source.dim), np.float32)
            values[order] = source.take(flat[order])
            out = torch.zeros(rows.shape + (source.dim,))
            out[torch.from_numpy(mask)] = torch.from_numpy(values)
            return out
        g = None
        if self.source is not None:
            g = ((fill(source or data.inputs[self.variant], rows_frozen) - self.mu) / self.sd).clamp(-6.0, 6.0)
        return fill(data.h, rows_base), g, torch.from_numpy(mask)

    @torch.no_grad()
    def predict(self, model, data: Windows, idx, chunk=256, source=None):
        """Predicted age (years) of recordings ``idx`` from their first ``K_EVAL`` windows."""
        model.eval()
        out = []
        for s in range(0, len(idx), chunk):
            h, g, mask = self.batch(data, idx[s:s + chunk], source=source)
            out.append(model(h, g, mask)[0])
        return torch.cat(out).numpy() * self.stats[1] + self.stats[0]

    def preload(self, idx):
        """The frozen input of recordings ``idx`` in memory, when it is otherwise read from disk
        (19.5 kB a window for a per-channel input of 9,728 values)."""
        if not isinstance(self.source, DiskRows):
            return None
        rows = self.data.rows_frozen[idx]
        return Preloaded(self.source, rows[rows >= 0])

    def train(self, fit_idx, sel_idx, seed, epochs, lr, weight_decay, bag_size=8, bags=32,
              entropy_weight=0.01, log=print, fit_source=None, sel_source=None):
        data = self.data
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = BagNet(0 if self.variant.endswith("only") else data.h.dim,
                       self.source.dim if self.source is not None else 0)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        steps = epochs * math.ceil(len(fit_idx) / bags)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        y = torch.from_numpy((data.age - self.stats[0]) / self.stats[1])
        best = (math.inf, None, -1)
        for epoch in range(epochs):
            model.train()
            t0 = time.time()
            perm = fit_idx[rng.permutation(len(fit_idx))]
            for s in range(0, len(perm), bags):
                b = perm[s:s + bags]
                score = rng.random((len(b), K_EVAL))
                score[data.rows_base[b] < 0] = -1.0            # absent windows last
                h, g, mask = self.batch(data, b, np.argsort(-score, axis=1)[:, :bag_size], source=fit_source)
                pred, alpha = model(h, g, mask)
                loss = F.huber_loss(pred, y[b], delta=1.0) + entropy_weight * attention_entropy_gap(alpha, mask)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            mae = float(np.abs(self.predict(model, data, sel_idx, source=sel_source) - data.age[sel_idx]).mean())
            if mae < best[0]:
                best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
            log(f"      epoch {epoch}: selection MAE {mae:.3f} ({time.time() - t0:.0f} s)")
        model.load_state_dict(best[1])
        return model, best[0], best[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="cache of the fold model (mil_cache.py --run)")
    ap.add_argument("--frozen", required=True, help="cache of the frozen encoder (per-channel readout)")
    ap.add_argument("--recordings", required=True, help="the probe's sample (fm_probe.py sample)")
    ap.add_argument("--work", required=True, help="folder for the channel-averaged embeddings and the predictions")
    ap.add_argument("--out", required=True, help="result table (csv)")
    ap.add_argument("--fits", nargs="+", default=["train", "val"], choices=["train", "val"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, nargs=2, default=[12, 40], metavar=("TRAIN", "VAL"),
                    help="epochs for the fit sets train (625 steps each) and val (125 steps each)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--select-max", type=int, default=2000,
                    help="fit set train: this many of the validation recordings choose the epoch (seeded sample)")
    ap.add_argument("--preload-gb", type=float, default=3.5,
                    help="a per-channel input is held in memory for the recordings that fit in this (GB): "
                         "those that choose the epoch, and the fit recordings too when they fit as well")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--pool-folders", nargs="+", default=["train", "val"],
                    help="cache folders that hold the training / validation recordings (a smoke test: val)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.work, exist_ok=True)
    name = os.path.basename(os.path.normpath(args.frozen))
    stats = json.load(open(os.path.join(args.base, "run.json")))["pred_stats"]     # the fold model's target stats
    probe = json.load(open(args.recordings))["probe"]

    pool = Windows(args.base, args.frozen, tuple(args.pool_folders), args.work, name)   # training + validation recordings
    test = Windows(args.base, args.frozen, ("test",), args.work, name)
    frame, _ = fc.test_split()
    test_idx = test.subset(frame.index)
    frame = frame.loc[test.recordings[test_idx]]
    val = fc.cv_validation(min_age=18.0)
    subject = val[val.fold == 0].subject.reindex(probe["val"])
    people = subject.dropna().unique()
    held = set(np.random.default_rng(0).permutation(people)[:len(people) // 5])     # 20 % of the people choose the epoch
    chosen = np.random.default_rng(0).permutation(probe["val"])[:args.select_max]
    sets = {"train": (pool.subset(probe["train"]), pool.subset(chosen)),
            "val": (pool.subset(subject.index[subject.notna() & ~subject.isin(held)]),
                    pool.subset(subject.index[subject.isin(held)]))}
    print(f"{name}: {len(pool.recordings)} cached training / validation recordings, {len(test_idx)} adult test recordings")

    rows, preds = [], {}
    for fit in args.fits:
        fit_idx, sel_idx = sets[fit]
        epochs = args.epochs[0] if fit == "train" else args.epochs[1]
        print(f"fit set {fit}: {len(fit_idx)} recordings to fit, {len(sel_idx)} to choose the epoch, {epochs} epochs")
        for variant in args.variants:
            runs, fit_source, sel_source = [], None, None
            for seed in range(args.seeds):
                print(f"  {variant}, seed {seed}", flush=True)
                runner = Runner(pool, variant, fit_idx, stats, seed)
                if seed == 0 and isinstance(runner.source, DiskRows):
                    gb = K_EVAL * runner.source.dim * 2 / 2 ** 30          # per recording, float16
                    if (len(fit_idx) + len(sel_idx)) * gb <= args.preload_gb:
                        fit_source = sel_source = runner.preload(np.concatenate([fit_idx, sel_idx]))
                    elif len(sel_idx) * gb <= args.preload_gb:
                        sel_source = runner.preload(sel_idx)
                model, sel_mae, epoch = runner.train(fit_idx, sel_idx, seed, epochs, args.lr, args.weight_decay,
                                                     log=lambda s: print(s, flush=True),
                                                     fit_source=fit_source, sel_source=sel_source)
                p = runner.predict(model, test, test_idx)
                runs.append((sel_mae, epoch, float(np.abs(p - frame.age).mean()), p))
                print(f"    best epoch {epoch}: selection MAE {sel_mae:.3f}, test MAE {runs[-1][2]:.3f}", flush=True)
            preds[fit, variant] = np.mean([r[3] for r in runs], 0)
            rows.append({"fit": fit, "variant": variant, "seeds": args.seeds, "fit recordings": len(fit_idx),
                         "selection recordings": len(sel_idx),
                         "best epochs": " ".join(str(r[1]) for r in runs),
                         "selection MAE": float(np.mean([r[0] for r in runs])),
                         "test MAE, one seed": float(np.mean([r[2] for r in runs])),
                         "test MAE, seed spread": float(np.max([r[2] for r in runs]) - np.min([r[2] for r in runs])),
                         "test MAE": float(np.abs(preds[fit, variant] - frame.age).mean())})
            del fit_source, sel_source
            pd.DataFrame({"recording": frame.index, "pred": preds[fit, variant]}).to_parquet(
                os.path.join(args.work, f"{name}_pred_{fit}_{variant.strip('+ ').replace(' ', '_')}.parquet"))
    for row in rows:
        ref = preds.get((row["fit"], "base"))
        if row["variant"] != "base" and ref is not None:
            d, lo, hi = fc.paired_delta(preds[row["fit"], row["variant"]] - frame.age, ref - frame.age, frame.subject)
            row.update({"delta": d, "delta lo": lo, "delta hi": hi, "delta [95 % CI]": fc.fmt_delta(d, lo, hi)})
    out = pd.DataFrame(rows)
    for label, col in (("fold model as trained", "P4 f0"), ("fold model + fine-tuned REVE f0, mean", None)):
        p = frame[col] if col else frame[["P4 f0", "REVE f0"]].mean(axis=1)
        out = pd.concat([out, pd.DataFrame([{"fit": "reference", "variant": label,
                                             "test MAE": float(np.abs(p - frame.age).mean())}])], ignore_index=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.drop(columns=[c for c in out if c.endswith((" lo", " hi"))]).round(3).to_string(index=False))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

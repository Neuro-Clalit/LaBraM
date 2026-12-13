#!/usr/bin/env python
"""Status simulation for a cascade multi-task bag run (``model.multitask_head.cascade``).

The cascade head predicts the report status (and, with ``data.multitask_targets``,
the diagnosis groups) and feeds the probabilities into the age head
(``labram/layers/mlp_head.py::CascadeMultiTaskHead``). This script holds each
recording's pooled feature fixed and re-runs the head with the status input
replaced, so the only thing that changes between scenarios is what the age
head is told about the status:

* ``factual``   the predicted probabilities (the model as trained and scored)
* ``label``     the known labels (the predicted probability where unknown)
* ``normal``    every class 0 ("this recording is normal, no diagnosis")
* ``abnormal``  status 1, diagnosis groups as predicted
* ``<group>``   status 1, that diagnosis group 1, every other group 0

A healthy-anchored head (``model.multitask_head.anchor``,
``docs/healthy_anchored_brain_age.md``) has the gate class ``reference/outside``
among its outputs: ``normal`` sets it to 0, so ``pred_normal`` is the brain age on
the healthy scale, and ``abnormal`` / ``<group>`` set it to 1.

Per recording it writes the age prediction of every scenario (years), the
predicted probabilities and the known labels to
``<out>/<split>_status_simulation.parquet``; per group of recordings (report
status, diagnosis group, source dataset, age band) it writes the mean change in
predicted age against ``factual`` with a 95 % bootstrap interval over subjects
to ``<out>/<split>_status_shift.csv``. Cells under ``--min-n`` recordings or
``--min-subjects`` subjects are suppressed (the Harvard data-use agreement).
``<out>/<split>_brain_age_gap.csv`` holds, per group, the gap between the age
predicted under ``normal`` and the calendar age, as it is and against the
healthy reference recordings (normal report, no diagnosis) of the same age band
(:func:`brain_age_gap`), next to the same two numbers for ``factual`` and for
the ``--reference-run``.
``<out>/class_metrics.csv`` holds the status head's ROC-AUC / PR-AUC per split,
source dataset and class, in the columns of ``docs/data/e2p_per_class.csv``
(``scripts/multitask_per_class_table.py``); ``--class-reference`` prints that
table's values next to them.

The shift is a property of the model: how much the age head relies on its
status input for this recording. It is not an estimate of what the patient's
EEG would look like without the pathology (the feature still carries it).

    python scripts/status_counterfactual.py --run /data/runs/.../fold_0 --cv-fold \\
        --data-path /data/datasets/HEEDB/v4.1/cohorts/tuh_heedb_v1 --splits val test --out /data/runs/.../status_sim \\
        --reference-run /data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/fold_0     # age MAE against P4
    # the tables again from saved parquets, no model:
    python scripts/status_counterfactual.py --report-only --out /data/runs/.../status_sim --splits val test
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

AGE_BANDS = [(18, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 200)]
BASE = ("factual", "label", "normal", "abnormal")
GATE = "reference/outside"                 # labram.layers.mlp_head.ANCHOR_CLASS


def short(name: str) -> str:
    return str(name).split("/")[-1]


def band_label(lo: int, hi: int) -> str:
    return f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+"


def scenarios(names):
    """``{scenario: status vector [C] or 'label' or None}`` for the class outputs
    ``names`` (status first). NaN = keep the predicted probability of that class."""
    c = max(1, len(names))
    gate = list(names).index(GATE) if GATE in names else None     # the anchored head's gate class
    abnormal = torch.full((c,), float("nan"))
    abnormal[0] = 1.0
    out = {"factual": None, "label": "label", "normal": torch.zeros(c), "abnormal": abnormal}
    for k in range(1, c):
        if k == gate:
            continue
        v = torch.zeros(c)
        v[0] = v[k] = 1.0
        out[short(names[k])] = v
    if gate is not None:                   # outside the healthy reference in every non-normal scenario
        for name, v in out.items():
            if isinstance(v, torch.Tensor) and name != "normal":
                v[gate] = 1.0
    return out


@torch.no_grad()
def simulate(model, dataset, ch_names, device, mil_cfg, names, target_stats, batch_size=12,
             channel_drop=None, num_workers=8) -> pd.DataFrame:
    """One row per recording of ``dataset``: ``pred_<scenario>`` (years), ``prob_<class>``,
    ``true_<class>`` and ``age``. The encoder and the attention pool run once per
    recording; every scenario, ``factual`` included, runs only the head on the pooled
    feature, in float32."""
    import labram.utils as utils
    from labram.data.bags import RecordingBagDataset, collate_bags
    from labram.layers import CascadeMultiTaskHead
    from labram.train.channel_drop import ChannelDropper
    from labram.train.train_mil import prepare
    m = getattr(model, "module", model)
    head = m.head
    if not isinstance(head, CascadeMultiTaskHead):
        raise ValueError("the status simulation needs a run with model.multitask_head.cascade=true")
    names = list(names) or ["status_abnormal"]
    plan = scenarios(names)
    bags = RecordingBagDataset(dataset, train=False, max_windows=mil_cfg.eval_max_windows)
    loader = torch.utils.data.DataLoader(bags, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, collate_fn=collate_bags)
    dropper = ChannelDropper.from_config(channel_drop, ch_names)
    pooled = {}
    hook = head.register_forward_pre_hook(lambda _m, args: pooled.__setitem__("z", args[0]))
    rows = {"recording": [], "age": []}
    cols = {f"pred_{s}": [] for s in plan}
    cols.update({f"prob_{short(n)}": [] for n in names})
    cols.update({f"true_{short(n)}": [] for n in names})
    model.eval()
    try:
        for batch in loader:
            x4, ci, bag, y, stems = prepare(batch, device, ch_names, dropper, m.mil, train=False)
            y = y.reshape(len(y), -1)
            labels = y[:, 1:]
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                model(x4, ci, bag=bag)
            # The head again on the pooled feature it read, in float32 for every scenario: under
            # autocast its output is half precision, whose step (about 0.02 years) is of the size
            # of a small shift. `factual` then differs from the scored output by that rounding only.
            z = pooled["z"].float()
            for name, value in plan.items():
                if value is None:
                    out = o = head(z)
                else:
                    with head.intervene(value):
                        o = head(z, status=labels)
                cols[f"pred_{name}"].append(o.float()[:, 0].cpu())
            prob = torch.sigmoid(out.float()[:, 1:]).cpu()
            for k, n in enumerate(names):
                cols[f"prob_{short(n)}"].append(prob[:, k])
                cols[f"true_{short(n)}"].append(labels[:, k].float().cpu())
            rows["recording"] += [str(s) for s in stems]
            rows["age"].append(y[:, 0].float().cpu())
    finally:
        hook.remove()
    df = pd.DataFrame({"recording": rows["recording"],
                       "age": utils.denormalize(torch.cat(rows["age"]).numpy(), target_stats)})
    for k, v in cols.items():
        v = torch.cat(v).numpy()
        df[k] = utils.denormalize(v, target_stats) if k.startswith("pred_") else v
    return df


def _boot(values: np.ndarray, subjects: np.ndarray, n_boot: int, seed: int = 0):
    """Mean and the 95 % interval of the mean, resampling subjects."""
    _, inv = np.unique(subjects, return_inverse=True)
    n = inv.max() + 1
    s, c = np.bincount(inv, values, n), np.bincount(inv, minlength=n).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(n_boot, n))
    means = s[pick].sum(1) / c[pick].sum(1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarise(df: pd.DataFrame, min_n: int = 10, min_subjects: int = 10, n_boot: int = 1000) -> pd.DataFrame:
    """The shift table of one split. ``df``: the frame of :func:`simulate` with
    ``subject`` and ``family`` columns. One row per (family, kind, group); per
    scenario ``shift_<s>`` = mean(pred_<s> - pred_factual) with ``_lo`` / ``_hi``
    and ``mae_<s>``; ``gap_factual`` = mean(pred_factual - age)."""
    classes = [c[len("true_"):] for c in df.columns if c.startswith("true_")]
    scen = [c[len("pred_"):] for c in df.columns if c.startswith("pred_") and c != "pred_factual"]
    status = df[f"true_{classes[0]}"]
    sets = [("all", "all", np.ones(len(df), bool)), ("status", "normal", (status == 0).to_numpy()),
            ("status", "abnormal", (status == 1).to_numpy()), ("status", "unknown", status.isna().to_numpy())]
    bands = _bands(df["age"].to_numpy())
    for k, (lo, hi) in enumerate(AGE_BANDS):
        band, label = bands == k, band_label(lo, hi)
        sets += [("normal_age", label, band & (status == 0).to_numpy()),
                 ("abnormal_age", label, band & (status == 1).to_numpy())]
    inside = reference_mask(df)
    sets += [("reference", "inside", inside == 1), ("reference", "outside", inside == 0),
             ("reference", "unknown", np.isnan(inside))]
    for g in classes[1:]:
        if g != short(GATE):
            sets.append(("pathology", g, (df[f"true_{g}"] == 1).to_numpy()))
    rows = []
    for family in ["all"] + sorted(df["family"].dropna().unique()):
        fam = np.ones(len(df), bool) if family == "all" else (df["family"] == family).to_numpy()
        for kind, group, mask in sets:
            x = df[mask & fam]
            if not len(x):
                continue
            row = {"family": family, "kind": kind, "group": group}
            if len(x) < min_n or x["subject"].nunique() < min_subjects:
                rows.append({**row, "suppressed": True})          # small cell: not reported
                continue
            sub = x["subject"].to_numpy()
            row.update(n=len(x), n_subjects=x["subject"].nunique(), age_mean=float(x["age"].mean()),
                       prob_status=float(x[f"prob_{classes[0]}"].mean()),
                       mae_factual=float((x["pred_factual"] - x["age"]).abs().mean()))
            row["gap_factual"], row["gap_factual_lo"], row["gap_factual_hi"] = _boot(
                (x["pred_factual"] - x["age"]).to_numpy(), sub, n_boot)
            for s in scen:
                if kind == "pathology" and s not in BASE and s != group:
                    continue                                      # a group's own scenario only
                d = (x[f"pred_{s}"] - x["pred_factual"]).to_numpy()
                row[f"shift_{s}"], row[f"shift_{s}_lo"], row[f"shift_{s}_hi"] = _boot(d, sub, n_boot)
                row[f"mae_{s}"] = float((x[f"pred_{s}"] - x["age"]).abs().mean())
            rows.append(row)
    return pd.DataFrame(rows)


def reference_mask(df: pd.DataFrame) -> np.ndarray:
    """Per recording 1 = healthy reference (normal report and no positive diagnosis group),
    0 = outside it (abnormal report or a positive group), NaN = unknown (no report, no
    positive group): the rule of ``dataset_maker/make_multitask_targets.py::reference_class``
    on the ``true_<class>`` columns, so it is the same for runs with and without the gate
    class."""
    classes = [c for c in df.columns if c.startswith("true_") and c != f"true_{short(GATE)}"]
    t = df[classes].to_numpy(dtype=float)
    positive = (np.nan_to_num(t, nan=0.0) > 0).any(axis=1)
    return np.where(positive, 0.0, np.where(t[:, 0] == 0, 1.0, np.nan))


def _bands(age: np.ndarray) -> np.ndarray:
    """Index into ``AGE_BANDS`` per recording (-1 = outside every band). The age is rounded
    to 0.001 y first: it is the de-normalised float32 target, so an age of exactly 50 can
    read 49.999996."""
    age = np.round(np.asarray(age, dtype=float), 3)
    out = np.full(len(age), -1)
    for k, (lo, hi) in enumerate(AGE_BANDS):
        out[(age >= lo) & (age < hi)] = k
    return out


def brain_age_gap(df: pd.DataFrame, min_n: int = 10, min_subjects: int = 10, n_boot: int = 1000,
                  seed: int = 0) -> pd.DataFrame:
    """Brain-age gap per group of one split, for each prediction column present among
    ``pred_normal`` (the status input set to "normal, no diagnosis": the healthy-scale brain
    age of an anchored head), ``pred_factual`` and ``pred_reference`` (another run).

    Per (family, kind, group) and prediction ``m``: ``mae_m``; ``gap_m`` = mean(pred - age);
    ``adj_m`` = mean over the group's recordings of (pred - age) minus the mean gap of the
    healthy reference recordings (:func:`reference_mask`) of the same family selection and
    10-year age band, with ``adj_m_lo`` / ``adj_m_hi`` from resampling subjects (group and
    reference together). Age bands with fewer than ``min_n`` reference recordings are left
    out of ``adj``; ``covered`` is the share of the group's recordings in the bands used.
    Kinds: ``reference`` (inside / outside / unknown), ``reference_age`` (the reference per
    age band; its ``adj`` is 0 by construction), ``pathology`` (recordings with the diagnosis
    group), ``pathology_age`` (a group per age band). Small cells are suppressed."""
    models = [m for m in ("normal", "factual", "reference") if f"pred_{m}" in df]
    classes = [c[len("true_"):] for c in df.columns if c.startswith("true_")]
    inside = reference_mask(df)
    band = _bands(df["age"].to_numpy())
    sets = [("reference", "inside", inside == 1), ("reference", "outside", inside == 0),
            ("reference", "unknown", np.isnan(inside))]
    sets += [("reference_age", band_label(*AGE_BANDS[k]), (inside == 1) & (band == k))
             for k in range(len(AGE_BANDS))]
    for g in classes[1:]:
        if g == short(GATE):
            continue
        has = (df[f"true_{g}"] == 1).to_numpy()
        sets.append(("pathology", g, has))
        sets += [("pathology_age", f"{g} {band_label(*AGE_BANDS[k])}", has & (band == k))
                 for k in range(len(AGE_BANDS))]
    rng = np.random.default_rng(seed)
    rows = []
    for family in ["all"] + sorted(df["family"].dropna().unique()):
        fam = np.ones(len(df), bool) if family == "all" else (df["family"] == family).to_numpy()
        _, sub = np.unique(df["subject"].to_numpy()[fam], return_inverse=True)
        n_sub, nb = sub.max() + 1 if len(sub) else 0, len(AGE_BANDS)
        if not n_sub:
            continue
        pick = rng.integers(0, n_sub, size=(n_boot, n_sub))
        mult = np.zeros((n_boot, n_sub), np.float32)                 # how often each subject is drawn
        np.add.at(mult, (np.arange(n_boot)[:, None], pick), 1.0)
        b, ref = band[fam], (inside[fam] == 1) & (band[fam] >= 0)
        gaps = {m: (df[f"pred_{m}"] - df["age"]).to_numpy()[fam] for m in models}
        use = np.bincount(b[ref], minlength=nb) >= min_n                # bands with a reference mean

        def per_subject(mask, values):                                  # [n_sub, bands] sums
            out = np.zeros((n_sub, nb))
            np.add.at(out, (sub[mask], b[mask]), values[mask])
            return out
        ones = np.ones(fam.sum())
        ref_cnt = per_subject(ref, ones)
        ref_sum = {m: per_subject(ref & np.isfinite(gaps[m]), np.nan_to_num(gaps[m])) for m in models}
        for kind, group, mask in sets:
            x = df[mask & fam]
            if not len(x):
                continue
            row = {"family": family, "kind": kind, "group": group}
            if len(x) < min_n or x["subject"].nunique() < min_subjects:
                rows.append({**row, "suppressed": True})
                continue
            g = mask[fam] & (b >= 0) & use[np.clip(b, 0, nb - 1)]
            row.update(n=len(x), n_subjects=x["subject"].nunique(), age_mean=float(x["age"].mean()),
                       covered=float(g.sum() / len(x)))
            grp_cnt = per_subject(g, ones)
            for m in models:
                e = (x[f"pred_{m}"] - x["age"]).to_numpy()
                row[f"mae_{m}"], row[f"gap_{m}"] = float(np.nanmean(np.abs(e))), float(np.nanmean(e))
                if not g.any():
                    continue
                grp_sum = per_subject(g, np.nan_to_num(gaps[m]))

                def adjusted(w):                                        # w: [..., n_sub] subject weights
                    mean_ref = (w @ ref_sum[m]) / np.maximum(w @ ref_cnt, 1e-9)
                    cnt = w @ grp_cnt
                    return ((w @ grp_sum) - cnt * mean_ref)[..., use].sum(-1) / np.maximum(cnt[..., use].sum(-1), 1e-9)
                boot = adjusted(mult.astype(np.float64))
                row[f"adj_{m}"] = float(adjusted(np.ones(n_sub)))
                row[f"adj_{m}_lo"], row[f"adj_{m}_hi"] = (float(np.quantile(boot, 0.025)),
                                                           float(np.quantile(boot, 0.975)))
            rows.append(row)
    return pd.DataFrame(rows)


def reference_predictions(run_dir: str, split: str) -> pd.Series:
    """Recording predictions (years) of a linear-head bag run (e.g. the P4 fold model) on
    ``split``, from the bag-weight parquets it wrote, at its best validation epoch."""
    import glob
    import re

    def load(path):
        d = pd.read_parquet(path)
        return d.assign(w=d.alpha * d.window_pred).groupby("recording").agg(pred=("w", "sum"), age=("age", "first"))
    val = sorted(glob.glob(os.path.join(run_dir, "analysis", "val_bag_weights_epoch*.parquet")))
    if not val:
        raise FileNotFoundError(f"no analysis/val_bag_weights_epoch*.parquet under {run_dir}")
    mae = {path: float((load(path).pred - load(path).age).abs().mean()) for path in val}
    epoch = re.search(r"epoch(\d+)", os.path.basename(min(mae, key=mae.get))).group(1)
    return load(os.path.join(run_dir, "analysis", f"{split}_bag_weights_epoch{epoch}.parquet"))["pred"]


def paired_mae(df: pd.DataFrame, ref: pd.Series, n_boot: int = 1000) -> dict:
    """MAE of ``pred_factual`` against the reference model on the recordings both scored,
    with a 95 % subject-bootstrap interval of the difference."""
    j = df.set_index("recording").join(ref.rename("ref"), how="inner")
    ea, eb = (j["ref"] - j["age"]).abs().to_numpy(), (j["pred_factual"] - j["age"]).abs().to_numpy()
    diff, lo, hi = _boot(eb - ea, j["subject"].to_numpy(), n_boot)
    return {"n": len(j), "mae_reference": float(ea.mean()), "mae": float(eb.mean()), "diff": diff, "lo": lo, "hi": hi}


def class_metrics(frames: dict, run: str = "run") -> pd.DataFrame:
    """The status head scored as a classifier: per split x dataset (``all`` / ``TUH`` /
    ``HEEDB``) x class the known labels, positives, ROC-AUC, PR-AUC and threshold metrics
    of ``scripts/multitask_per_class_table.py`` (the columns of
    ``docs/data/e2p_per_class.csv``), from the recording-level probabilities and labels of
    the simulation frames ``{split: frame}``. Unknown labels are left out; a class with one
    label value in a cell, or a HEEDB cell under 10 positives, has no row."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from multitask_per_class_table import per_class
    parts = []
    for split, df in frames.items():
        for c in [c[len("true_"):] for c in df.columns if c.startswith("true_")]:
            parts.append(pd.DataFrame({"run": run, "split": split, "recording": df["recording"].to_numpy(),
                                       "target": c, "p": df[f"prob_{c}"].to_numpy(),
                                       "y": df[f"true_{c}"].to_numpy()}))
    return per_class(pd.concat(parts, ignore_index=True))


def against_class_reference(table: pd.DataFrame, reference: pd.DataFrame, run: str = None) -> pd.DataFrame:
    """``table`` (:func:`class_metrics`) joined with a reference table of the same columns
    (``run`` = its first run unless given) on split, dataset and class: ROC-AUC and PR-AUC of
    both and the difference in ROC-AUC. Only cells both tables have."""
    ref = reference[reference["run"] == (run or reference["run"].iloc[0])]
    keys = ["split", "dataset", "target"]
    j = table[keys + ["known", "positives", "roc_auc", "pr_auc"]].merge(
        ref[keys + ["roc_auc", "pr_auc"]], on=keys, suffixes=("", "_ref"))
    j["roc_auc_diff"] = j["roc_auc"] - j["roc_auc_ref"]
    return j


def add_groups(df: pd.DataFrame, root: str) -> pd.DataFrame:
    """``subject`` and ``family`` (harvard / temple) of every recording, from the
    cohort's ``cohort.parquet`` when it has one."""
    from labram.eval.window_confidence import subject_of
    df = df.copy()
    df["subject"] = [subject_of(s) for s in df["recording"]]
    df["family"] = "all"
    path = os.path.join(str(root), "cohort.parquet")
    if os.path.exists(path):
        c = pd.read_parquet(path).set_index("stem")
        if "subject" in c:
            df["subject"] = df["recording"].map(c["subject"].astype(str)).fillna(df["subject"])
        if "corpus" in c:
            df["family"] = np.where(df["recording"].map(c["corpus"]) == "heedb", "harvard", "temple")
    return df


def load_run(run_dir, data_path, checkpoint, splits, cv_fold, stage_dir=None, eval_minutes=None,
             targets=None, cv_split=None, class_targets=True):
    """(model on CPU, config, bundle with the class targets attached) of a trained run.
    ``cv_split``: the fold partition when the run folder has no ``cv_split.json`` of its own;
    ``class_targets=False`` leaves the loaders' targets as the run trained them (a run without
    class outputs)."""
    import labram.models.registry  # noqa: F401
    from labram.data import get_dataset_bundle
    from labram.data.staging import stage_bundle
    from labram.data.window_selection import (
        WindowSelection, apply_window_selection, enable_abnormal_target, enable_multitask_targets)
    from labram.eval.loading import load_run_config
    from labram.runs.run_finetune import get_model
    cfg = load_run_config(os.path.join(run_dir, "run_config.yaml"))
    cfg.data.data_path = data_path
    if stage_dir is not None:
        cfg.data.stage_dir = stage_dir
    if eval_minutes is not None:
        cfg.data.eval_minutes = eval_minutes
    if targets:
        cfg.data.multitask_targets = targets
    bundle = get_dataset_bundle(cfg.data.dataset, data_path, data_format=cfg.data.data_format)
    if cv_fold:
        from labram.data.cross_validation import apply_cv_split, materialize_fold
        split = json.load(open(cv_split or os.path.join(run_dir, "cv_split.json")))
        bundle = materialize_fold(apply_cv_split(bundle, split), int(cfg.cross_validation.fold), bundle)
    bundle = apply_window_selection(bundle, WindowSelection.from_data_config(cfg.data))
    if cfg.data.drop_channels:
        from labram.data.channel_selection import drop_channels
        drop_channels(bundle, cfg.data.drop_channels)
    for split in splits if class_targets else ():   # class targets before staging (it re-roots the loaders)
        if cfg.data.multitask_targets:
            cfg.model.multitask_head.class_names = enable_multitask_targets(
                getattr(bundle, split), cfg.data.multitask_targets)
        else:
            enable_abnormal_target(getattr(bundle, split))
    stage_bundle(bundle, cfg.data.stage_dir, reserve_gb=cfg.data.stage_reserve_gb,
                 splits=tuple(s for s in ("val", "test", "train") if s in splits))
    cfg.model.nb_classes, cfg.model.task = bundle.nb_classes, bundle.task
    model = get_model(cfg)
    state = torch.load(os.path.join(run_dir, checkpoint), map_location="cpu", weights_only=False)
    key = "model_ema" if (cfg.evaluation.use_ema and "model_ema" in state) else "model"
    model.load_state_dict(state[key])
    return model.eval(), cfg, bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", help="run folder (run_config.yaml + checkpoint; a CV fold folder with --cv-fold)")
    ap.add_argument("--data-path", help="the cohort the run was trained on")
    ap.add_argument("--checkpoint", default="checkpoint-best.pth")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--cv-fold", action="store_true", help="rebuild the run's fold from its cv_split.json")
    ap.add_argument("--targets", default=None, help="override data.multitask_targets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bag-batch-size", type=int, default=12)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--stage-dir", default=None)
    ap.add_argument("--eval-minutes", type=float, default=None)
    ap.add_argument("--pred-stats", nargs=2, type=float, default=None, metavar=("MEAN", "STD"),
                    help="the run's target mean / std (default: the rebuilt split's)")
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--min-subjects", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--report-only", action="store_true", help="tables from the saved parquets")
    ap.add_argument("--class-reference", default=None,
                    help="a per-class table of another run (docs/data/e2p_per_class.csv): its ROC-AUC "
                         "next to this run's status head")
    ap.add_argument("--reference-run", default=None,
                    help="a linear-head bag run scored on the same splits (the P4 fold model): "
                         "paired age MAE of this run against it")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.report_only:
        if not (args.run and args.data_path):
            ap.error("--run and --data-path are needed unless --report-only")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg, bundle = load_run(args.run, args.data_path, args.checkpoint, args.splits, args.cv_fold,
                                      args.stage_dir, args.eval_minutes, args.targets)
        model.to(device)
        stats = tuple(args.pred_stats) if args.pred_stats else bundle.target_stats
        for split in args.splits:
            df = simulate(model, getattr(bundle, split), bundle.ch_names, device, cfg.mil,
                          cfg.model.multitask_head.class_names, stats, batch_size=args.bag_batch_size,
                          channel_drop=getattr(cfg, "channel_drop", None), num_workers=args.num_workers)
            df = add_groups(df, getattr(getattr(bundle, split), "root", args.data_path))
            df.to_parquet(os.path.join(args.out, f"{split}_status_simulation.parquet"))
    frames = {}
    for split in args.splits:
        df = frames[split] = pd.read_parquet(os.path.join(args.out, f"{split}_status_simulation.parquet"))
        table = summarise(df, args.min_n, args.min_subjects, args.n_boot)
        table.to_csv(os.path.join(args.out, f"{split}_status_shift.csv"), index=False)
        show = [c for c in ("family", "kind", "group", "n", "age_mean", "prob_status", "mae_factual", "gap_factual",
                            "shift_normal", "shift_normal_lo", "shift_normal_hi", "shift_abnormal", "shift_label")
                if c in table]
        print(f"\n== {split}: change in predicted age against the factual prediction (years)")
        print(table[table.get("suppressed") != True][show].round(2).to_string(index=False))  # noqa: E712
        if args.reference_run:
            ref = reference_predictions(args.reference_run, split)
            r = paired_mae(df, ref, args.n_boot)
            json.dump(r, open(os.path.join(args.out, f"{split}_vs_reference.json"), "w"), indent=1)
            print(f"{split}: age MAE {r['mae_reference']:.3f} (reference) -> {r['mae']:.3f} (this run), "
                  f"diff {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], n {r['n']}")
            df = df.join(ref.rename("pred_reference"), on="recording")
        gap = brain_age_gap(df, args.min_n, args.min_subjects, args.n_boot)
        gap.to_csv(os.path.join(args.out, f"{split}_brain_age_gap.csv"), index=False)
        show = [c for c in ("family", "kind", "group", "n", "age_mean", "covered", "mae_normal", "gap_normal",
                            "adj_normal", "adj_normal_lo", "adj_normal_hi", "adj_factual", "adj_reference")
                if c in gap]
        keep = (gap.get("suppressed") != True) & gap["kind"].isin(["reference", "pathology"])  # noqa: E712
        print(f"\n== {split}: gap of the age predicted under 'normal' (years); adj = against the healthy "
              f"reference of the same age band")
        print(gap[keep][show].round(2).to_string(index=False))
    classes = class_metrics(frames)
    classes.round(4).to_csv(os.path.join(args.out, "class_metrics.csv"), index=False)
    status = classes[classes["target"] == classes["target"].iloc[0]] if len(classes) else classes
    print("\n== status head: report status per split and source dataset")
    print(status[["split", "dataset", "known", "positives", "roc_auc", "pr_auc"]].round(3).to_string(index=False))
    if args.class_reference and len(classes):
        j = against_class_reference(classes, pd.read_csv(args.class_reference))
        j.round(4).to_csv(os.path.join(args.out, "class_metrics_vs_reference.csv"), index=False)
        print(f"\n== ROC-AUC per class against {args.class_reference} (test split, all sources)")
        print(j[(j["split"] == "test") & (j["dataset"] == "all")].drop(columns=["split", "dataset"])
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()

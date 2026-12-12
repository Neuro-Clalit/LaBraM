# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# Recording-level multiple-instance (bag) training and evaluation (mil.*).
# ---------------------------------------------------------
"""End-to-end MIL fine-tuning (``mil.enabled``; ``docs/b1_attention_mil_plan.md``).

A batch is ``B`` recordings x up to ``K`` windows (``labram/data/bags.py``).
The real windows are encoded by the transformer on their present channels,
pooled per recording by ``model.mil`` (``labram/layers/bag_pool.py``) and the
existing head predicts once per recording; the loss is the run's criterion on
the recording target, plus the attention-entropy term for softmax pools and an
optional feature-retention term (MSE to the initial encoder's window features).

:func:`train_one_epoch_bags` and :func:`evaluate_bags` take the same keyword
arguments as ``train_finetune.train_one_epoch`` / ``evaluate`` (plus
``mil_cfg``) and return the same kind of stats dict, so ``train_loop`` swaps
them in unchanged. Evaluation reports per-recording metrics (overall, per
cohort and per dataset) as the primary set, the per-window head predictions as
``window_*``, and the mean of the window predictions as ``case_mean_*`` -- the
mean-pooling benchmark inside the same model.
"""

import copy
import math
import os
import sys
import types
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from einops import rearrange

import labram.utils as utils
from labram.layers.bag_pool import MILPooling, attention_entropy_gap
from labram.losses.outputs import LossBreakdown
from labram.losses.regression import (
    AgeGapCovariancePenalty, MultiTaskAgeCriterion, model_condition, regression_output, regression_target)
from labram.models.codebook_aux import get_codebook_aux
from labram.optim_factory import apply_lr_wd_schedule, optimizer_update
from labram.train.augment import augment_batch
from labram.train.channel_drop import ChannelDropper
from labram.utils.logging import get_logger

logger = get_logger(__name__)
COMPETING_POOLS = ("gated", "query")
_N_DESC = None


DESCRIPTOR_CHUNK = 64


def window_descriptors(x_uv: torch.Tensor) -> torch.Tensor:
    """Quality + STFT + wavelet descriptors ``[N, Q]`` of raw windows ``[N, C, L]`` (uV).

    Computed ``DESCRIPTOR_CHUNK`` windows at a time: the wavelet transform holds
    ``[N, C, F, L]`` complex coefficients, about 19 GB for the thousands of
    windows of one long evaluation bag. Every descriptor is per window, so the
    chunks give the same result."""
    from labram.mil.cache import all_descriptors
    parts = []
    for i in range(0, max(x_uv.shape[0], 1), DESCRIPTOR_CHUNK):
        d = all_descriptors(x_uv[i:i + DESCRIPTOR_CHUNK].float())
        parts.append(torch.stack(list(d.values()), -1))
    return torch.cat(parts)


def n_descriptors() -> int:
    """Descriptor count including the minute column."""
    global _N_DESC
    if _N_DESC is None:
        x = torch.randn(1, 3, 2000)
        _N_DESC = window_descriptors(x).shape[-1] + 1
    return _N_DESC


# ----------------------------------------------------------------- model / optim
def attach_mil(model: torch.nn.Module, mil_cfg) -> torch.nn.Module:
    """Give ``model`` its bag pooling (``model.mil``), sized to the head input. With
    ``mil.window_features`` the model first gets its handcrafted-feature branch
    (``model.window_feat``) and a head that reads [class token, features]."""
    if getattr(mil_cfg, "window_features", "off") != "off":
        from labram.layers.window_features import WindowFeatureBranch
        from labram.layers.mlp_head import CascadeMultiTaskHead
        old = model.head
        if not isinstance(old, (torch.nn.Linear, CascadeMultiTaskHead)):
            raise ValueError("mil.window_features needs the linear head (model.head_type=linear) or the "
                             "cascade multi-task head (model.multitask_head.cascade)")
        n_rec = 0
        if getattr(mil_cfg, "recording_features", ""):
            from labram.features.slow_dynamics import BANDS, KINDS
            n_rec = 19 * len(BANDS) * len(KINDS)
        model.window_feat = WindowFeatureBranch(mil_cfg.feature_dim, mil_cfg.feature_dropout,
                                                extra=getattr(mil_cfg, "feature_extra", []) or [],
                                                recording_features=n_rec,
                                                norm=getattr(mil_cfg, "feature_norm", "none"),
                                                families=getattr(mil_cfg, "feature_families", []) or [])
        if isinstance(old, CascadeMultiTaskHead):
            head = old.widened(model.window_feat.out_dim)       # every layer that reads the feature
        else:
            head = torch.nn.Linear(old.in_features + model.window_feat.out_dim, old.out_features)
            with torch.no_grad():                # class-token part as built; feature part at the same scale
                head.weight[:, :old.in_features] = old.weight
                head.weight[:, old.in_features:].normal_(std=float(old.weight.std()))
                head.bias.copy_(old.bias)
        model.head = head
    dim = model.head.in_features if hasattr(model.head, "in_features") else model.num_features
    kw = dict(score_input=mil_cfg.score_input, dropout=mil_cfg.dropout,
              time_encoding=mil_cfg.time_encoding)
    if mil_cfg.pool == "gated":
        kw.update(attn_dim=mil_cfg.attn_dim, branches=mil_cfg.branches,
                  gated=getattr(mil_cfg, "gated", True),
                  temperature=mil_cfg.temperature, topk_mask_prob=mil_cfg.topk_mask_prob)
    elif mil_cfg.pool == "sigmoid":
        kw.update(attn_dim=mil_cfg.attn_dim)
    elif mil_cfg.pool == "query":
        kw.update(heads=mil_cfg.heads, self_attention=mil_cfg.self_attention)
    model.mil = MILPooling(dim, mil_cfg.pool, n_descriptors(), **kw)
    return model


def split_head_lr(optimizer: torch.optim.Optimizer, model: torch.nn.Module, scale: float) -> None:
    """Move the pool and head parameters into their own param groups with
    ``lr_scale`` multiplied by ``scale`` (the schedule applies ``lr_scale``)."""
    if scale == 1.0:
        return
    model = getattr(model, "module", model)
    fast = {id(p) for n, p in model.named_parameters() if n.startswith(("mil.", "head.", "window_feat."))}
    new_groups = []
    for g in optimizer.param_groups:
        moved = [p for p in g["params"] if id(p) in fast]
        if not moved:
            continue
        g["params"] = [p for p in g["params"] if id(p) not in fast]
        ng = {k: v for k, v in g.items() if k != "params"}
        ng["params"] = moved
        ng["lr_scale"] = g.get("lr_scale", 1.0) * scale
        ng["mil_base_lr_scale"] = g.get("lr_scale", 1.0)
        ng["mil_lr_factor"] = scale
        new_groups.append(ng)
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    for ng in new_groups:
        optimizer.add_param_group(ng)
    logger.info("MIL: pool + head learning rate x%.2f (%d params)", scale, len(fast))


@torch.no_grad()
def set_head_lr_scale(optimizer: torch.optim.Optimizer, on: bool) -> None:
    """Switch the pool + head ``head_lr_scale`` multiplier on (bag epochs) or off
    (the window phase of ``mil.window_epochs``, where the head trains like E2L's)."""
    for g in optimizer.param_groups:
        if "mil_lr_factor" in g:
            g["lr_scale"] = g["mil_base_lr_scale"] * (g["mil_lr_factor"] if on else 1.0)


def phased_lr_schedule(base_schedule, mil_cfg, optim_cfg, epochs: int, steps_per_epoch: int):
    """Per-step LR of the phased schedule: unchanged unless ``mil.bag_lr`` > 0, then a
    cosine over the window epochs only (peak ``optim_cfg.lr``, its warm-up) followed
    by the bag epochs restarting at ``bag_lr`` (``bag_warmup_epochs`` warm-up, cosine
    to ``optim_cfg.min_lr``)."""
    if mil_cfg is None or not mil_cfg.enabled or getattr(mil_cfg, "bag_lr", 0) <= 0:
        return base_schedule
    w = mil_cfg.window_epochs
    win = utils.cosine_scheduler(optim_cfg.lr, optim_cfg.min_lr, w, steps_per_epoch,
                                 warmup_epochs=min(optim_cfg.warmup_epochs, w))
    bag = utils.cosine_scheduler(mil_cfg.bag_lr, optim_cfg.min_lr, epochs - w, steps_per_epoch,
                                 warmup_epochs=mil_cfg.bag_warmup_epochs)
    return np.concatenate([win, bag])


def bag_phase(mil_cfg, epoch: int):
    """(in the window phase, encoder frozen) for ``epoch`` under the phased schedule:
    ``window_epochs`` window-level epochs, then ``freeze_encoder_epochs`` bag epochs
    with the encoder frozen, then joint bag training."""
    w = getattr(mil_cfg, "window_epochs", 0)
    return epoch < w, w <= epoch < w + mil_cfg.freeze_encoder_epochs


def fit_descriptor_norm(model, loader, device, n_batches: int) -> None:
    """Fit ``model.mil.desc_norm`` on the descriptors of the first training bags."""
    m = getattr(model, "module", model)
    if m.mil.desc_norm is None or bool(m.mil.desc_fitted):
        return
    rows = []
    for i, (x, _, _, minutes, mask) in enumerate(loader):
        if i >= n_batches:
            break
        x, mask = x.to(device), mask.to(device)
        d = window_descriptors(x[mask])
        rows.append(torch.cat([d, minutes.to(device)[mask][:, None]], -1).cpu())
    m.mil.desc_norm.fit(torch.cat(rows))
    m.mil.desc_fitted.fill_(True)
    logger.info("MIL: descriptor standardization fitted on %d windows", sum(len(r) for r in rows))


def fit_window_features(model, loader, device, n_batches: int, ch_names) -> None:
    """Fit the handcrafted-feature branch (``mil.window_features``) on the windows of the first
    training bags: tangent-space references and standardization, stored in the checkpoint."""
    m = getattr(model, "module", model)
    branch = getattr(m, "window_feat", None)
    if branch is None or bool(branch.extract.fitted):
        return
    if utils.get_world_size() > 1:
        raise NotImplementedError("mil.window_features: fit the features in a single-process run first "
                                  "(the fitted statistics are then in its checkpoint)")
    branch.set_channels(utils.get_channel_indices(ch_names))
    rows, stems = [], []
    for i, (x, _, st, _, mask) in enumerate(loader):
        if i >= n_batches:
            break
        rows.append(x[mask])
        stems.extend(st)
    x = torch.cat(rows)
    branch.extract.fit(x.to(device))
    if branch.green is not None:
        branch.green.init_stats(branch.extract.car(x.to(device).float()))
    logger.info("MIL: window features (%d per window%s) fitted on %d windows", branch.extract.n_features,
                "".join(f", {b}" for b in branch.extract.extra) + (", green" if branch.green is not None else ""),
                len(x))
    if branch.rec is not None:
        raw = branch.rec.lookup(stems, device)
        found = int((~torch.isnan(raw).all(1)).sum())
        if found < len(stems) // 2:
            raise ValueError(f"mil.recording_features: only {found} of {len(stems)} training recordings "
                             "are in the loaded tables")
        branch.rec.fit(raw)
        logger.info("MIL: recording features (%d) standardised on %d of %d training recordings",
                    branch.rec.n_in, found, len(stems))


def load_recording_features(model, roots, mil_cfg) -> None:
    """Load the per-recording table ``mil.recording_features`` from each folder of ``roots``
    (the cohort and the external test sets) into the model's recording block."""
    m = getattr(model, "module", model)
    branch = getattr(m, "window_feat", None)
    name = getattr(mil_cfg, "recording_features", "")
    if branch is None or branch.rec is None or not name:
        return
    for root in roots:
        path = os.path.join(str(root), name) if root else ""
        if path and os.path.exists(path):
            logger.info("MIL: %d recording feature rows from %s", branch.rec.load_table(path), path)
        elif root:
            logger.warning("MIL: no recording features at %s (those recordings get the training mean)", path)


# ------------------------------------------------------------------ batches
def prepare(batch, device, ch_names, dropper, mil, augment_cfg=None, train=False):
    """(x4 [N, C, A, T], channel_indices, bag dict, y [B, ...]) of a bag batch."""
    x, y, stems, minutes, mask = batch
    x = x.to(device, non_blocking=True)
    mask = mask.to(device)
    minutes = minutes.to(device)
    xr = x[mask]                                                   # [N, C, L] uV
    q = None
    if mil.needs_descriptors:
        d = window_descriptors(xr)
        q = torch.zeros(*mask.shape, d.shape[-1] + 1, device=device)
        q[mask] = torch.cat([d, minutes[mask][:, None]], -1)
    xr = xr.float() / 100
    if train and augment_cfg is not None:
        xr = augment_batch(xr, augment_cfg, ch_names)
    x4 = rearrange(xr, "N C (A T) -> N C A T", T=200)
    bag = {"mask": mask, "q": q, "t": minutes, "stems": list(stems)}
    if dropper is not None:
        bag["present"] = dropper.present(x4)
        bag["ci_all"] = dropper.ci_all
    return x4, utils.get_channel_indices(ch_names), bag, y.float().to(device), stems


def _bag_loss(criterion, out, y):
    target = y.unsqueeze(-1) if y.dim() == 1 else y
    loss = criterion(out, target)
    if isinstance(loss, LossBreakdown):
        loss = loss.total
    return loss, target


_REF = {}


def _reference_encoder(model, path=None):
    """A frozen copy of the model as it was at its first bag epoch (retention):
    the start of training, or the end of the window phase (``mil.window_epochs``).
    With ``path`` the snapshot is saved there, and a resumed run reloads it
    instead of copying the resumed (already moved) weights."""
    key = id(model)
    if key not in _REF:
        m = getattr(model, "module", model)
        ref = copy.deepcopy(m).eval()
        if path and os.path.exists(path):
            ref.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
            logger.info("MIL retention: reference encoder loaded from %s", path)
        elif path and utils.is_main_process():
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save({"model": m.state_dict()}, path)
            logger.info("MIL retention: reference encoder saved to %s", path)
        for p in ref.parameters():
            p.requires_grad_(False)
        _REF[key] = ref
    return _REF[key]


_AGE_GAP = {}


def _age_gap_penalty(model, mil_cfg) -> AgeGapCovariancePenalty:
    """The run's age-gap penalty (``mil.age_gap_weight``; at weight 0 a monitor of the running
    covariance between target and error). One per model, kept over the epochs."""
    key = id(model)
    if key not in _AGE_GAP:
        _AGE_GAP[key] = AgeGapCovariancePenalty(getattr(mil_cfg, "age_gap_weight", 0.0),
                                                getattr(mil_cfg, "age_gap_momentum", 0.99))
    return _AGE_GAP[key]


# ------------------------------------------------------------------- train
def train_one_epoch_bags(model, criterion, data_loader, optimizer, device, epoch, loss_scaler,
                         trainer_cfg=None, optim_cfg=None, num_training_steps_per_epoch=None,
                         model_ema=None, log_writer=None, start_steps=0, lr_schedule_values=None,
                         wd_schedule_values=None, ch_names=None, target_stats=None, mixup_cfg=None,
                         augment_cfg=None, channel_drop_cfg=None, mil_cfg=None, out_dir=None,
                         **_ignored) -> Dict[str, float]:
    model.train(True)
    m = getattr(model, "module", model)
    dropper = ChannelDropper.from_config(channel_drop_cfg, ch_names)
    update_freq = trainer_cfg.update_freq if trainer_cfg is not None else 1
    clip_grad = getattr(optim_cfg, "clip_grad", None)
    _, frozen = bag_phase(mil_cfg, epoch)
    head_frozen = frozen and getattr(mil_cfg, "freeze_head", False)
    for p in m.head.parameters():
        p.requires_grad_(not head_frozen)
    if frozen:
        logger.info("MIL epoch %d: encoder frozen (%s only)", epoch, "pool" if head_frozen else "pool + head")
    retention = mil_cfg.retention_weight > 0 and not frozen
    codebook_aux = get_codebook_aux(model)
    window_loss = getattr(mil_cfg, "window_loss_weight", 0.0) > 0
    ref = (_reference_encoder(model, os.path.join(out_dir, "retention_reference.pth") if out_dir else None)
           if mil_cfg.retention_weight > 0 else None)
    mixup_on = (mixup_cfg is not None and getattr(mixup_cfg, "enabled", False))
    age_gap = _age_gap_penalty(model, mil_cfg)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    optimizer.zero_grad()
    std = target_stats[1] if target_stats else 1.0
    for step_i, batch in enumerate(metric_logger.log_every(data_loader, 50, header)):
        step = step_i // update_freq
        if num_training_steps_per_epoch is not None and step >= num_training_steps_per_epoch:
            continue
        it = start_steps + step
        if step_i % update_freq == 0:
            apply_lr_wd_schedule(optimizer, it, lr_schedule_values, wd_schedule_values)
        x4, ci, bag, y, _ = prepare(batch, device, ch_names, dropper, m.mil, augment_cfg, train=True)
        bag["no_grad_encoder"] = frozen
        y_window = y                       # unmixed recording targets for the window loss
        if mixup_on and np.random.rand() < getattr(mixup_cfg, "prob", 1.0):
            lam = float(np.random.beta(mixup_cfg.alpha, mixup_cfg.alpha))
            perm = torch.randperm(y.shape[0], device=device)
            bag["mix"] = (perm, lam)
            y = lam * y + (1 - lam) * y[perm]
        # a cascade head's known status labels: the (mixed) class columns of the target
        bag["condition"] = model_condition(criterion, y.reshape(len(y), -1))
        if codebook_aux is not None and not frozen:
            codebook_aux.start()
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            out, alpha, h = model(x4, ci, bag=bag)
            loss, target = _bag_loss(criterion, out, y)
            ent = attention_entropy_gap(alpha.float(), bag["mask"])
            if mil_cfg.pool in COMPETING_POOLS and mil_cfg.entropy_weight > 0:
                loss = loss + mil_cfg.entropy_weight * ent
            # covariance of the (possibly mixed) target and the error: penalised in the
            # trained-encoder bag epochs (mil.age_gap_weight), tracked in all of them
            gap_loss, gap_cov = age_gap(
                regression_output(criterion, out).reshape(len(y), -1)[:, 0],
                regression_target(criterion, y.reshape(len(y), -1))[:, 0], penalise=not frozen)
            loss = loss + gap_loss
            win_loss = None
            if window_loss and not frozen:
                # per-window age loss: the head on each window's embedding vs. its recording's target
                b_idx = bag["mask"].nonzero(as_tuple=True)[0]
                yw = y_window[b_idx]
                win_loss, _ = _bag_loss(criterion, m.apply_head(h.to(m.head_dtype()),
                                                                model_condition(criterion, yw.reshape(len(yw), -1))),
                                        yw)
                loss = loss + mil_cfg.window_loss_weight * win_loss
            ret_loss = None
            if retention:
                with torch.no_grad():
                    _, _, h_ref = ref(x4, ci, bag={**bag, "mix": None, "condition": None,
                                                   "no_grad_encoder": True})
                ret_loss = F.mse_loss(h.float(), h_ref.float())
                loss = loss + mil_cfg.retention_weight * ret_loss
        # codebook_aux: terms of this step's window encodings (trained-encoder epochs).
        aux_stats = {}
        if codebook_aux is not None and not frozen:
            aux_loss, aux_stats = codebook_aux.finish()
            aux_stats["aux_task_loss"] = float(loss.detach())
            if aux_loss is not None:
                loss = loss + aux_loss
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            logger.error("Loss is %s, stopping training", loss_value)
            sys.exit(1)
        update = (step_i + 1) % update_freq == 0
        grad_norm = optimizer_update(loss / update_freq, optimizer=optimizer, loss_scaler=loss_scaler,
                                     parameters=model.parameters(), clip_grad=clip_grad,
                                     update_grad=update, model_ema=model_ema, model=model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        # against the (possibly mixed) target the loss saw
        pred = regression_output(criterion, out.detach()).float().reshape(len(y), -1)[:, 0]
        tgt = regression_target(criterion, y.reshape(len(y), -1))[:, 0]
        mae = float((pred - tgt).abs().mean()) * std
        metric_logger.update(loss=loss_value, mae=mae, attn_entropy_gap=float(ent),
                             attn_max=float(alpha.max(-1).values.mean()))
        if not frozen:
            metric_logger.update(age_gap_cov=gap_cov)
            if age_gap.weight > 0:
                metric_logger.update(age_gap_loss=float(gap_loss))
        if aux_stats:
            metric_logger.update(**aux_stats)
        if ret_loss is not None:
            metric_logger.update(retention_loss=float(ret_loss))
        if win_loss is not None:
            metric_logger.update(window_loss=float(win_loss))
        if grad_norm is not None:
            metric_logger.update(grad_norm=float(grad_norm))
        metric_logger.update(lr=max(g["lr"] for g in optimizer.param_groups))
        if log_writer is not None:
            log_writer.update(loss=loss_value, head="loss")
            log_writer.update(mae=mae, attn_entropy_gap=float(ent), head="mil")
            if not frozen:
                log_writer.update(age_gap_cov=gap_cov, head="mil")
            if aux_stats:
                log_writer.update(**aux_stats, head="codebook_aux")
            log_writer.set_step()
    metric_logger.synchronize_between_processes()
    logger.info("Averaged stats: %s", metric_logger)
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats["samples_processed"] = len(data_loader.dataset)
    return stats


# -------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate_bags(data_loader, model, device, header='Test:', ch_names=None, metrics=None,
                  eval_cfg=None, log_writer=None, head=None, epoch=None, task='regression',
                  target_stats=None, criterion=None, channel_drop_cfg=None, mil_cfg=None,
                  out_dir=None, nb_classes=1, **_ignored) -> Dict[str, float]:
    from labram.train import train_finetune as tf
    model.eval()
    m = getattr(model, "module", model)
    dropper = ChannelDropper.from_config(channel_drop_cfg, ch_names)
    preds, trues, groups, losses = [], [], [], []
    multitask = isinstance(criterion, MultiTaskAgeCriterion)
    win = {"recording": [], "slot": [], "minute": [], "alpha": [], "window_pred": []}
    metric_logger = utils.MetricLogger(delimiter="  ")
    for batch in metric_logger.log_every(data_loader, 50, header):
        x4, ci, bag, y, stems = prepare(batch, device, ch_names, dropper, m.mil)
        # known status labels: read by a cascade head only under intervene('label')
        y2 = y.reshape(len(y), -1)
        bag["condition"] = model_condition(criterion, y2) if criterion is not None else None
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            out, alpha, h = model(x4, ci, bag=bag)
            cond_w = bag["condition"]
            if cond_w is not None:
                cond_w = cond_w[bag["mask"].nonzero(as_tuple=True)[0]]
            wout = m.apply_head(h.to(m.head_dtype()), cond_w)
        if criterion is not None:
            loss, _ = _bag_loss(criterion, out.float(), y)
            losses.append(float(loss))
        preds.append(regression_output(criterion, out.float()).reshape(len(y), -1)[:, 0].cpu()
                     if criterion is not None else out.float()[:, 0].cpu())
        trues.append(regression_target(criterion, y.reshape(len(y), -1))[:, 0].cpu()
                     if criterion is not None else y.reshape(len(y), -1)[:, 0].cpu())
        if multitask:
            # the class columns ride along with the age (one gather keeps them aligned)
            preds[-1] = torch.cat((preds[-1][:, None], torch.sigmoid(out.float()[:, 1:]).cpu()), 1)
            trues[-1] = torch.cat((trues[-1][:, None], y2[:, 1:].float().cpu()), 1)
        groups += list(stems)
        mask = bag["mask"]
        b_idx, k_idx = mask.nonzero(as_tuple=True)
        wpred = (regression_output(criterion, wout.float()) if criterion is not None else wout.float())
        win["recording"] += [stems[i] for i in b_idx.tolist()]
        win["slot"] += k_idx.tolist()
        win["minute"] += bag["t"][mask].tolist()
        win["alpha"] += alpha.float()[mask].tolist()
        win["window_pred"] += wpred.reshape(len(b_idx), -1)[:, 0].tolist()
    pred = torch.cat(preds).numpy()
    true = torch.cat(trues).numpy()
    if tf._is_sharded_loader(data_loader):
        pred, true, groups = utils.gather_sharded_eval(pred, true, groups,
                                                       total=tf._loader_dataset_len(data_loader))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            parts = [None] * utils.get_world_size()
            torch.distributed.all_gather_object(parts, win)
            win = {k: sum((p[k] for p in parts), []) for k in win}
    class_prob = class_true = None
    if multitask:
        pred, class_prob = pred[:, 0], pred[:, 1:]
        true, class_true = true[:, 0], true[:, 1:]
    pred = utils.denormalize(pred, target_stats)
    true = utils.denormalize(true, target_stats)
    wdf = pd.DataFrame(win).drop_duplicates(["recording", "slot"])
    wdf["window_pred"] = utils.denormalize(wdf["window_pred"].to_numpy(), target_stats)
    age = dict(zip(groups, true))
    wdf["age"] = wdf["recording"].map(age)

    ret, _, _, _, _ = tf._window_and_case_metrics(pred, true, groups, "mean", metrics, False,
                                                  nb_classes, False, task)
    base = getattr(data_loader.dataset, "base", data_loader.dataset)
    ret.update(tf._cohort_metrics(types.SimpleNamespace(dataset=base), pred, true, groups, "mean",
                                  metrics, False, nb_classes, task, log_writer, head, epoch,
                                  per_dataset=eval_cfg is None or getattr(eval_cfg, "per_dataset_metrics", True),
                                  by_label=True))
    wtrue = wdf["age"].to_numpy()
    for k, v in utils.regression_metrics_fn(wdf["window_pred"].to_numpy(), wtrue, ["mae", "rmse", "r2"]).items():
        ret[f"window_{k}"] = v
    mean_pool = wdf.groupby("recording")["window_pred"].mean()
    rec_true = pd.Series(age)
    for k, v in utils.regression_metrics_fn(mean_pool.to_numpy(), rec_true.reindex(mean_pool.index).to_numpy(),
                                            ["mae", "rmse", "r2"]).items():
        ret[f"case_mean_{k}"] = v
    g = wdf.groupby("recording")["alpha"]
    n = g.size()
    ent = g.apply(lambda a: float(-(a * np.log(np.clip(a, 1e-12, None))).sum()))
    ret["attn_entropy_gap"] = float((np.log(n.clip(lower=1)) - ent).mean())
    ret["attn_max"] = float(g.max().mean())
    if losses:
        ret["loss"] = float(np.mean(losses))
    if multitask:
        # status (+ diagnosis groups) per recording, from the bag-level class outputs
        if class_prob.shape[1] == 1 and np.isfinite(class_true).all():
            ret.update(tf._abnormal_metrics(class_prob, class_true, list(groups), "mean"))
        else:
            ret.update(tf._multitask_class_metrics(class_prob, class_true, list(groups), "mean",
                                                   criterion.class_names))
    ret["samples_processed"] = len(wdf)
    if (out_dir and mil_cfg is not None and mil_cfg.save_weights and utils.is_main_process()
            and head in ("val", "test")):
        d = os.path.join(out_dir, "analysis")
        os.makedirs(d, exist_ok=True)
        wdf.to_parquet(os.path.join(d, f"{head}_bag_weights_epoch{int(epoch or 0):02d}.parquet"))
    logger.info("%s recording MAE %.3f (window mean-pool %.3f, window %.3f), attention max %.3f",
                header, ret.get("mae", float("nan")), ret["case_mean_mae"], ret["window_mae"], ret["attn_max"])
    return ret

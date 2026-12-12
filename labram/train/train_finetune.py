# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# By Wei-Bang Jiang
# Based on BEiT-v2, timm, DeiT, and DINO code bases
# https://github.com/microsoft/unilm/tree/master/beitv2
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit/
# https://github.com/facebookresearch/dino
# ---------------------------------------------------------
import contextlib
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.utils.data
from timm.utils import ModelEma
from einops import rearrange

import labram.utils as utils
from labram.configs.loss_config import LossConfig
from labram.configs.optim_config import OptimizerConfig
from labram.configs.train_config import (
    AugmentConfig, ChannelDropConfig, EvaluationConfig, LoggingConfig, MixupConfig, TrainerConfig)
from labram.data.bundles import CLASSIFICATION as TASK_CLASSIFICATION
from labram.data.bundles import REGRESSION as TASK_REGRESSION
from labram.losses import (
    AbnormalConditionedAgeCriterion, CodebookRegularizedCriterion, LossBreakdown,
    MultiTaskAgeCriterion, SessionFeatureAgeCriterion, build_downstream_criterion,
    model_condition, regression_output, regression_target)
from labram.losses.regression import downstream_term_name
from labram.losses.outputs import LossBreakdown
from labram.utils.regression_metrics import LOWER_IS_BETTER
from labram.train.augment import augment_batch
from labram.train.channel_drop import ChannelDropper
from labram.train.early_stopping import should_stop
from labram.train.mixup import mixup_batch
from labram.models.codebook_aux import get_codebook_aux
from labram.models.outputs import PredictorOutput
from labram.optim_factory import (
    apply_lr_wd_schedule,
    compute_component_grad_norms,
    log_lr_wd_grad_metrics,
    optimizer_update,
)
from labram.utils import plots

logger = utils.get_logger(__name__)


def train_class_batch(
    model: torch.nn.Module,
    samples: torch.Tensor,
    target: torch.Tensor,
    criterion: torch.nn.Module,
    channel_indices: Optional[Sequence[int]],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[LossBreakdown]]:
    """Run the model + criterion. Returns ``(loss, logits, breakdown)``.

    For the codebook-regularized criterion the model emits a ``PredictorOutput``
    and the criterion a ``LossBreakdown`` (component losses for logging); for the
    plain path ``outputs`` is already the logits tensor and ``breakdown`` is None.
    """
    # A label-conditioned age head takes the known normal/abnormal label as an
    # extra input, carried in the target's last column.
    condition = model_condition(criterion, target)
    outputs = (model(samples, channel_indices) if condition is None
               else model(samples, channel_indices, condition=condition))
    if isinstance(criterion, CodebookRegularizedCriterion):
        breakdown = criterion(outputs, target)
        return breakdown.total, outputs.logits, breakdown
    loss = criterion(outputs, target)
    # A multi-task criterion returns its components (age + abnormal) too.
    breakdown = loss if isinstance(loss, LossBreakdown) else None
    if breakdown is not None:
        loss = breakdown.total
    # A soft-label regression head emits bin logits and a multi-task head
    # [age, abnormal_logit]; the metrics score the criterion's scalar age
    # prediction (a no-op for every other criterion).
    return loss, regression_output(criterion, outputs), breakdown


def train_channel_drop_batch(model, samples, target, criterion, dropper: ChannelDropper,
                             drop_all: bool):
    """``train_class_batch`` for ``channel_drop``: rows without the channels run
    without them; with ``drop_all`` every row does, the loss is on that pass,
    and the consistency term (full vs dropped feature) is added. Returns
    ``(loss, scalar output, breakdown, consistency or None)``."""
    condition = model_condition(criterion, target)
    present = dropper.present(samples)
    dropped = dropper.drop_mask(present, dropper.draw() if drop_all else [])
    run = present & ~dropped
    run[~run.any(1)] = present[~run.any(1)]          # never drop a sample's last channel
    outputs, feat = dropper.forward(model, samples, run, condition=condition,
                                    return_features=True)
    loss = criterion(outputs, target)
    breakdown = loss if isinstance(loss, LossBreakdown) else None
    if breakdown is not None:
        loss = breakdown.total
    consistency = None
    if drop_all:
        # Logged on every augmented batch; enters the loss with lambda > 0.
        consistency = dropper.consistency(model, samples, present, present & ~run,
                                          feat, condition=condition)
        if dropper.cfg.consistency_weight > 0:
            loss = loss + dropper.cfg.consistency_weight * consistency
    return loss, regression_output(criterion, outputs), breakdown, consistency


def get_loss_scale_for_deepspeed(model: torch.nn.Module) -> float:
    optimizer = model.optimizer
    return optimizer.loss_scale if hasattr(optimizer, "loss_scale") else optimizer.cur_scale


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    trainer_cfg: TrainerConfig,
    optim_cfg: OptimizerConfig,
    num_training_steps_per_epoch: Optional[int] = None,
    model_ema: Optional[ModelEma] = None,
    log_writer: Optional[Any] = None,
    start_steps: Optional[int] = None,
    lr_schedule_values: Optional[Sequence[float]] = None,
    wd_schedule_values: Optional[Sequence[float]] = None,
    ch_names: Optional[List[str]] = None,
    is_binary: bool = True,
    eval_cfg: Optional[EvaluationConfig] = None,
    nb_classes: Optional[int] = None,
    task: str = TASK_CLASSIFICATION,
    target_stats: Optional[Tuple[float, float]] = None,
    logging_cfg: Optional[LoggingConfig] = None,
    metrics: Optional[List[str]] = None,
    mixup_cfg: Optional[MixupConfig] = None,
    augment_cfg: Optional[AugmentConfig] = None,
    channel_drop_cfg: Optional[ChannelDropConfig] = None,
) -> Dict[str, float]:
    update_freq = trainer_cfg.update_freq
    if nb_classes is None:
        nb_classes = 1 if is_binary else 2
    is_regression = task == TASK_REGRESSION
    if metrics is None:
        metrics = ['mae'] if is_regression else []
    # A regression target is a single float per window, so it is shaped like a
    # binary target (B, 1) -- but it must never be passed through a sigmoid or
    # scored as a probability.
    scalar_target = is_binary or is_regression
    detailed = eval_cfg is not None and eval_cfg.detailed_metrics
    agg_mode = eval_cfg.agg_windows if eval_cfg is not None else 'none'
    # Predictions are kept for the epoch-level report: the detailed one, and/or
    # the per-case pooling when the train loader yields case ids.
    collect_preds = detailed or agg_mode != 'none'
    log_grad_components = eval_cfg is not None and eval_cfg.log_grad_components
    grad_freq = eval_cfg.log_grad_freq if eval_cfg is not None else 0
    train_pred: List[torch.Tensor] = []
    train_true: List[torch.Tensor] = []
    train_groups: List = []
    # None => no gradient clipping. (Previously `clip_grad or 0`, which passed 0
    # to the scaler and clipped grad-norm to zero — i.e. zeroed all gradients —
    # whenever clip_grad was unset.)
    max_norm = optim_cfg.clip_grad
    use_mixup = mixup_cfg is not None and mixup_cfg.enabled
    if use_mixup and not is_regression:
        raise ValueError("mixup is only supported for the regression task")
    # mixup.sigma is in target units (years); the loop sees z-scored targets.
    mixup_sigma = mixup_cfg.sigma if use_mixup else 0.0
    if use_mixup and mixup_sigma > 0 and target_stats is not None:
        mixup_sigma = mixup_sigma / target_stats[1]

    channel_indices = None
    if ch_names is not None:
        channel_indices = utils.get_channel_indices(ch_names)
    dropper = ChannelDropper.from_config(channel_drop_cfg, ch_names)
    if dropper is not None and isinstance(criterion, CodebookRegularizedCriterion):
        raise ValueError("channel_drop is not supported with model.codebook_reg")
    codebook_aux = get_codebook_aux(model)
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    if loss_scaler is None:
        model.zero_grad()
        model.micro_steps = 0
    else:
        optimizer.zero_grad()

    step_timer = utils.StepTimer(
        device, precise_cuda=bool(getattr(logging_cfg, 'precise_cuda_timing', False)))
    sync_ctx = contextlib.ExitStack()
    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        data_time = step_timer.start_step()
        # A 3-element batch carries a per-window case id for case-level metrics.
        samples, targets = batch[0], batch[1]
        group_batch = batch[2] if len(batch) >= 3 else None
        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue
        global_step = start_steps + step
        # DDP all-reduces gradients in every backward; on the accumulation
        # micro-steps before an update that is wasted traffic, so they run
        # under no_sync() (forward included, as DDP requires) and only the
        # last micro-step of each update synchronises the summed gradients.
        sync_ctx.close()
        if (loss_scaler is not None and update_freq > 1
                and isinstance(model, torch.nn.parallel.DistributedDataParallel)
                and (data_iter_step + 1) % update_freq != 0):
            sync_ctx.enter_context(model.no_sync())
        # Update LR & WD for the first acc
        if lr_schedule_values is not None or wd_schedule_values is not None and data_iter_step % update_freq == 0:
            apply_lr_wd_schedule(optimizer, global_step, lr_schedule_values, wd_schedule_values)

        samples = samples.float().to(device, non_blocking=True) / 100
        # Label-preserving augmentations (training only), before mixup.
        samples = augment_batch(samples, augment_cfg, ch_names)
        samples = rearrange(samples, 'B N (A T) -> B N A T', T=200)
        
        targets = targets.to(device, non_blocking=True)
        if scalar_target:
            # A multi-task [age, abnormal] target is already (B, 2).
            targets = targets.float()
            if targets.dim() == 1:
                targets = targets.unsqueeze(-1)

        # Mixup across recordings: the windows (and targets) of this batch are
        # blended with a permuted copy, so no sample maps to one recording.
        # Mixed batches carry no case id, so they stay out of the per-case
        # train report (their running MAE is scored against the mixed target).
        mixed = use_mixup and torch.rand(()).item() < mixup_cfg.prob
        if mixed and dropper is not None:
            # Blend the channel_drop channels only where both partners have them.
            had = dropper.present(samples)
            samples, targets, _, perm = mixup_batch(samples, targets, mixup_cfg.alpha,
                                                    mixup_sigma, return_perm=True)
            samples = dropper.zero_missing(samples, had & had[perm])
        elif mixed:
            samples, targets, _ = mixup_batch(samples, targets, mixup_cfg.alpha, mixup_sigma)
        consistency = None
        if codebook_aux is not None:
            codebook_aux.start()

        if dropper is not None:
            # The random drop starts at channel_drop.start_epoch (missing channels are
            # always left out); the draw is skipped before it, so no batch is dropped.
            drop_all = (epoch >= getattr(dropper.cfg, "start_epoch", 0)
                        and torch.rand(()).item() < dropper.cfg.prob)
            if loss_scaler is None:
                samples = samples.half()
            with torch.amp.autocast(device.type, enabled=(device.type == 'cuda'
                                                           and loss_scaler is not None)):
                loss, output, breakdown, consistency = train_channel_drop_batch(
                    model, samples, targets, criterion, dropper, drop_all)
        elif loss_scaler is None:
            samples = samples.half()
            loss, output, breakdown = train_class_batch(
                model, samples, targets, criterion, channel_indices)
        else:
            with torch.amp.autocast(device.type, enabled=(device.type == 'cuda')):
                loss, output, breakdown = train_class_batch(
                    model, samples, targets, criterion, channel_indices)

        # codebook_aux: quantization / reconstruction terms of this step's
        # encoder forwards, added to the task loss (logged apart from it).
        aux_stats = {}
        if codebook_aux is not None:
            aux_loss, aux_stats = codebook_aux.finish()
            aux_stats["aux_task_loss"] = float(loss.detach())
            if aux_loss is not None:
                loss = loss + aux_loss

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            logger.error("Loss is %s, stopping training", loss_value)
            sys.exit(1)

        # Per-loss-component gradient norms (opt-in, periodic). Computed here —
        # before the full backward frees the graph — via autograd.grad with
        # retain_graph=True so the subsequent optimizer step is unaffected.
        component_grad_values = None
        if (log_grad_components and breakdown is not None and grad_freq > 0
                and global_step % grad_freq == 0):
            component_grad_values = compute_component_grad_norms(
                breakdown.components, model.parameters())

        if loss_scaler is None:
            loss /= update_freq
            model.backward(loss)
            model.step()

            if (data_iter_step + 1) % update_freq == 0:
                # model.zero_grad()
                # Deepspeed will call step() & model.zero_grad() automatic
                if model_ema is not None:
                    model_ema.update(model)
            grad_norm = None
            loss_scale_value = get_loss_scale_for_deepspeed(model)
        else:
            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= update_freq
            grad_norm = optimizer_update(
                loss, optimizer=optimizer, loss_scaler=loss_scaler,
                parameters=model.parameters(), clip_grad=max_norm,
                update_grad=(data_iter_step + 1) % update_freq == 0,
                create_graph=is_second_order, model_ema=model_ema, model=model)
            loss_scale_value = loss_scaler.state_dict().get("scale", 1.0)

        # ``step_scores`` are what a detailed epoch-level report is built from:
        # probabilities for classification, raw scalar predictions for regression.
        step_target = targets.detach().float().cpu()
        if is_regression:
            step_target = regression_target(criterion, step_target)
            step_scores = output.detach().float().cpu()
            # Report the running error in the target's own units (years), which
            # the normalized training loss does not give directly.
            step_metric = utils.regression_metrics_fn(
                utils.denormalize(step_scores.numpy(), target_stats),
                utils.denormalize(step_target.numpy(), target_stats),
                ["mae"],
            )["mae"]
        elif is_binary:
            step_scores = torch.sigmoid(output).detach().cpu()
            step_metric = utils.get_metrics(
                step_scores.numpy(), step_target.numpy(), ["accuracy"], is_binary)["accuracy"]
        else:
            step_scores = output.detach().float().cpu()
            step_metric = (output.max(-1)[-1] == targets.squeeze()).float().mean()

        # Accumulate predictions for the epoch-level train report.
        if collect_preds and not mixed:
            train_pred.append(step_scores)
            train_true.append(step_target)
            if group_batch is not None:
                train_groups.extend(list(group_batch))

        metric_logger.update(loss=loss_value)
        if aux_stats:
            metric_logger.update(**aux_stats)
        if consistency is not None:
            metric_logger.update(channel_drop_consistency=float(consistency.detach()))
        # Keep the meter name stable across tasks so the existing logging and
        # progress output need no branching; for regression it holds MAE.
        metric_logger.update(**{('mae' if is_regression else 'class_acc'): step_metric})
        metric_logger.update(loss_scale=loss_scale_value)

        # Per-component losses (classifier / magnitude / phase / quantize) when
        # the codebook-regularized criterion is in use.
        component_values = None
        if breakdown is not None:
            component_values = {f'{name}_loss': float(v.detach().mean())
                                for name, v in breakdown.components.items()}
            metric_logger.update(**component_values)
        # Every loss term in absolute units, for the ``loss_terms`` plot: the
        # (unweighted) components plus their weighted total, or the single
        # downstream term (``regression_loss`` / ``classifier_loss``) on the
        # plain path -- the same name the codebook path gives that term.
        if component_values is not None:
            loss_terms = {**component_values, 'total_loss': loss_value}
        else:
            loss_terms = {f'{downstream_term_name(task)}_loss': loss_value}

        if component_grad_values is not None:
            metric_logger.update(**component_grad_values)

        log_lr_wd_grad_metrics(metric_logger, optimizer, grad_norm, log_writer)
        step_timing = step_timer.end_step(data_time, samples.shape[0])
        step_timing.update(step_timer.collect_ready_gpu_times())
        metric_logger.update(**step_timing)

        if log_writer is not None:
            log_writer.update(**step_timing, head="timing")
            log_writer.update(loss=loss_value, head="loss")
            if aux_stats:
                log_writer.update(**aux_stats, head="codebook_aux")
            # ``train_*`` series per step; val/test add their per-epoch values.
            # (``_`` not ``/``: ClearML's TensorBoard capture would split a
            # ``/`` series into a separate plot.)
            log_writer.update(**{f'train_{k}': v for k, v in loss_terms.items()},
                              head="loss_terms")
            if is_regression:
                # Running per-batch window MAE, in years (O(10)) so it would
                # flatten the O(1) loss curve if it shared the "loss" plot. The
                # epoch-level per-case MAE of every split goes on "err".
                log_writer.update(mae=step_metric, head="train_step")
            else:
                log_writer.update(class_acc=step_metric, head="loss")
            # The AMP loss scale can reach ~65536; on its own "scale" plot so it
            # does not flatten the small-valued lr/wd series on the "opt" plot.
            log_writer.update(loss_scale=loss_scale_value, head="scale")
            # Components go to the writer as shares of their total (scale-free,
            # comparable across runs/loss weights) unless relative logging is
            # off; the console/`stats` meters above keep the raw magnitudes.
            for name, value in (utils.relative_components_if_enabled(
                    component_values, logging_cfg) or {}).items():
                log_writer.update(**{name: value}, head="loss")
            for name, value in (utils.relative_components_if_enabled(
                    component_grad_values, logging_cfg) or {}).items():
                log_writer.update(**{name: value}, head="grad")
            log_writer.set_step()

    metric_logger.update(**step_timer.finish())
    # gather the stats from all processes
    sync_ctx.close()
    metric_logger.synchronize_between_processes()
    logger.info("Averaged stats: %s", metric_logger)
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats['samples_processed'] = step_timer.samples_processed * utils.get_world_size()

    # Epoch-level train metrics over all accumulated train predictions, pooled
    # per case exactly like val/test when the loader yields case ids: case-level
    # keys are primary and the per-window ones are mirrored under ``window_*``.
    # These are the predictions made *during* the epoch (train mode, weights
    # still moving), not a separate eval pass -- and under DDP each rank pools
    # only its own shard of windows.
    if collect_preds and train_pred:
        p = torch.cat(train_pred, dim=0).numpy()
        t = torch.cat(train_true, dim=0).numpy()
        if is_regression:
            p = utils.denormalize(p, target_stats)
            t = utils.denormalize(t, target_stats)
        ret, report, window_ret, _, aggregated = _window_and_case_metrics(
            p, t, train_groups, agg_mode, metrics, is_binary, nb_classes, detailed, task)
        if aggregated:
            ret.update({f'window_{k}': v for k, v in window_ret.items()})
        stats.update(ret)
        if log_writer is not None:
            # Regression scalars are plotted per metric across splits by
            # train_loop (``_log_regression_epoch``); classification keeps
            # its per-split plots.
            if not is_regression:
                _log_eval_stats(log_writer, ret, head="train", epoch=epoch)
                if aggregated:
                    _log_eval_stats(log_writer, window_ret, head="train_window", epoch=epoch)
            _log_detailed_report(log_writer, report, "train", epoch, eval_cfg)
    return stats


@torch.no_grad()
def evaluate(
    data_loader: Iterable,
    model: torch.nn.Module,
    device: torch.device,
    header: str = 'Test:',
    ch_names: Optional[List[str]] = None,
    metrics: Optional[List[str]] = None,
    is_binary: bool = True,
    nb_classes: Optional[int] = None,
    eval_cfg: Optional[EvaluationConfig] = None,
    log_writer: Optional[Any] = None,
    head: Optional[str] = None,
    epoch: Optional[int] = None,
    task: str = TASK_CLASSIFICATION,
    target_stats: Optional[Tuple[float, float]] = None,
    loss_cfg: Optional[LossConfig] = None,
    logging_cfg: Optional[LoggingConfig] = None,
    criterion: Optional[torch.nn.Module] = None,
    channel_drop_cfg: Optional[ChannelDropConfig] = None,
) -> Dict[str, float]:
    """Evaluate a split.

    When ``eval_cfg.detailed_metrics`` is set (the default), the returned dict is
    augmented with the detailed classification report (F1, sensitivity,
    specificity, confusion-matrix cells, ...), and — when ``log_writer``/``head``
    are given — the confusion matrix and ROC/PR curves are pushed to the
    writer(s).

    Metrics are always computed per crop window (~10 s). Additionally, when
    ``eval_cfg.agg_windows`` selects an aggregation mode and the loader yields a
    per-window case id (a 3-tuple ``(X, y, case_id)``), the windows of each EEG
    case are pooled into one prediction per case and case-level metrics are
    computed *as well*. In that mode the returned dict's primary keys are the
    case-level metrics and the per-window metrics are mirrored under ``window_*``
    keys (and logged under a ``{head}_window`` plot); otherwise the primary keys
    are the per-window metrics.

    Pass the training ``criterion`` to score val/test with the same loss as
    training: a :class:`CodebookRegularizedCriterion` runs the full forward
    (decoder included) so ``loss`` is the same weighted total as the train loss
    and each unweighted term is returned as ``{name}_loss``. Any other (or no)
    criterion keeps the task's downstream criterion.

    For ``task='regression'`` the scalar output is scored directly (no sigmoid)
    and de-normalized with ``target_stats`` first, so the reported error is in the
    target's original units.

    When the loader shards its dataset across ranks (``distributed.dist_eval``),
    the per-rank predictions are all-gathered back into dataset order first, so
    metrics — per-case pooling in particular — see every window of every case
    exactly once rather than only the local shard.
    """
    if metrics is None:
        metrics = ['acc']
    if nb_classes is None:
        nb_classes = 1 if is_binary else 2
    is_regression = task == TASK_REGRESSION
    scalar_target = is_binary or is_regression
    channel_indices = None
    if ch_names is not None:
        channel_indices = utils.get_channel_indices(ch_names)
    # Dispatched on the task: scoring a regression run with the classification
    # criterion would silently compute cross-entropy on ages. ``loss_cfg`` is only
    # forwarded for regression (to pick mse/l1/huber) so the classification eval
    # criterion stays exactly what it was before this branch existed.
    regularized = isinstance(criterion, CodebookRegularizedCriterion)
    # A multi-task (age + abnormal) head keeps its two-term criterion, rebuilt
    # around an unweighted age loss (any age-balance weighting is train-only).
    multitask = isinstance(criterion, MultiTaskAgeCriterion)
    conditioned = isinstance(criterion, AbnormalConditionedAgeCriterion)
    with_session = isinstance(criterion, SessionFeatureAgeCriterion)
    if not regularized:
        abnormal_weight = criterion.abnormal_weight if multitask else None
        mt_extra = ((criterion.pathology_weight, criterion.class_names, criterion.pathology_reduction,
                     criterion.age_weight, criterion.age_input, criterion.status_input)
                    if multitask else None)
        criterion = build_downstream_criterion(
            task, 1 if is_binary else 2, loss_cfg if is_regression else None,
            target_stats=target_stats if is_regression else None)
        if multitask:
            criterion = MultiTaskAgeCriterion(criterion, abnormal_weight, *mt_extra)
        elif conditioned:
            criterion = AbnormalConditionedAgeCriterion(criterion)
        elif with_session:
            criterion = SessionFeatureAgeCriterion(criterion)

    dropper = ChannelDropper.from_config(channel_drop_cfg, ch_names)
    drop_cons_sum = drop_abs_sum = 0.0
    drop_cons_n = drop_abs_n = 0
    metric_logger = utils.MetricLogger(delimiter="  ")

    # switch to evaluation mode
    model.eval()
    pred = []
    true = []
    groups: List = []
    step_timer = utils.StepTimer(
        device, precise_cuda=bool(getattr(logging_cfg, 'precise_cuda_timing', False)))
    for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        data_time = step_timer.start_step()
        eeg_batch = batch[0]
        # A 3-element batch carries a per-window case id for aggregation.
        target = batch[1] if len(batch) >= 3 else batch[-1]
        group_batch = batch[2] if len(batch) >= 3 else None
        eeg_batch = eeg_batch.float().to(device, non_blocking=True) / 100
        eeg_batch = rearrange(eeg_batch, 'B N (A T) -> B N A T', T=200)
        target = target.to(device, non_blocking=True)
        if scalar_target:
            target = target.float()
            if target.dim() == 1:
                target = target.unsqueeze(-1)

        # compute output (classify_only skips the decoder branch on the
        # regularized model unless its loss terms are scored; the plain model
        # ignores the kwarg)
        with torch.amp.autocast(device.type, enabled=(device.type == 'cuda')):
            condition = model_condition(criterion, target)
            extra = {} if condition is None else {'condition': condition}
            if dropper is not None:
                # Each sample runs on its present (non-zero) channels; with
                # eval_consistency, also on a seeded random drop of the same rule.
                present = dropper.present(eeg_batch)
                output, feat = dropper.forward(model, eeg_batch, present, condition=condition,
                                               return_features=True)
                if dropper.cfg.eval_consistency:
                    gen = torch.Generator().manual_seed(step)
                    dropped = dropper.drop_mask(present, dropper.draw(gen))
                    run = present & ~dropped
                    run[~run.any(1)] = present[~run.any(1)]
                    out_d, feat_d = dropper.forward(model, eeg_batch, run, condition=condition,
                                                    return_features=True)
                    affected = (present & ~run).any(1)
                    if feat is not None and bool(affected.any()):
                        drop_cons_sum += float((feat[affected].float() - feat_d[affected].float())
                                               .pow(2).mean(-1).sum())
                        drop_cons_n += int(affected.sum())
                    err = (regression_output(criterion, out_d).float()
                           - regression_target(criterion, target).float()).abs()
                    drop_abs_sum += float(err.sum()) * (target_stats[1] if target_stats else 1.0)
                    drop_abs_n += err.numel()
            else:
                output = model(eeg_batch, channel_indices=channel_indices,
                               classify_only=not regularized, **extra)
            if regularized:
                breakdown = criterion(output, target)
                loss = breakdown.total
                metric_logger.update(**{f'{name}_loss': float(v.detach().mean())
                                        for name, v in breakdown.components.items()})
            if isinstance(output, PredictorOutput):
                output = output.logits
            if not regularized:
                loss = criterion(output, target)
                if isinstance(loss, LossBreakdown):
                    metric_logger.update(**{f'{name}_loss': float(v.detach().mean())
                                            for name, v in loss.components.items()})
                    loss = loss.total

        if multitask:
            # The abnormal column rides along with the age prediction (so the
            # sharded gather below keeps the two aligned) and is split off after.
            # every class column after the age: status (+ diagnosis groups)
            abnormal_prob = torch.sigmoid(output[..., 1:].float()).cpu()
            abnormal_true = target[..., 1:].float().cpu()
        if is_regression:
            # A scalar prediction, not a probability: no sigmoid. (A soft-label
            # head's bin logits become their expectation here.)
            output = regression_output(criterion, output).float().cpu()
        elif is_binary:
            output = torch.sigmoid(output).cpu()
        else:
            output = output.cpu()
        target = regression_target(criterion, target).float().cpu() if is_regression else target.cpu()
        if multitask:
            output = torch.cat((output, abnormal_prob), dim=-1)
            target = torch.cat((target, abnormal_true), dim=-1)

        pred.append(output)
        true.append(target)
        if group_batch is not None:
            groups.extend(list(group_batch))

        metric_logger.update(loss=loss.item())
        metric_logger.update(**step_timer.end_step(data_time, eeg_batch.shape[0]))
        metric_logger.update(**step_timer.collect_ready_gpu_times())
    metric_logger.update(**step_timer.finish())
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    logger.info('* loss {losses.global_avg:.3f}'.format(losses=metric_logger.loss))

    pred = torch.cat(pred, dim=0).numpy()
    true = torch.cat(true, dim=0).numpy()

    # With a DistributedSampler on the eval loader each rank holds only its
    # ~1/world_size shard; gather the shards back into dataset order before
    # computing any metric. (Without dist_eval every rank iterates the full
    # dataset, so there is nothing to gather.)
    if _is_sharded_loader(data_loader):
        pred, true, groups = utils.gather_sharded_eval(
            pred, true, groups, total=_loader_dataset_len(data_loader))
    if multitask:
        pred, abnormal_prob = pred[:, :1], pred[:, 1:]
        true, abnormal_true = true[:, :1], true[:, 1:]

    if is_regression:
        # Undo the loader's z-scoring once, on the gathered arrays, so every
        # downstream metric and aggregation works in the target's original units
        # (years, for age).
        pred = utils.denormalize(pred, target_stats)
        true = utils.denormalize(true, target_stats)

    agg_mode = eval_cfg.agg_windows if eval_cfg is not None else 'none'
    detailed = eval_cfg is None or eval_cfg.detailed_metrics
    loss_avg = metric_logger.loss.global_avg

    # Per-window ("per-crop") metrics: one prediction per ~10 s EEG window, plus
    # case-level ones when the windows carry case ids. Case-level metrics are the
    # primary set (a clinical decision is per EEG case, not per crop); the
    # per-window metrics are retained under ``window_*`` keys.
    ret, primary_report, window_ret, window_report, aggregated = _window_and_case_metrics(
        pred, true, groups, agg_mode, metrics, is_binary, nb_classes, detailed, task)
    window_ret['loss'] = loss_avg
    window_ret['samples_processed'] = step_timer.samples_processed * utils.get_world_size()

    if aggregated:
        ret['loss'] = loss_avg
        ret.update({f'window_{k}': v for k, v in window_ret.items()})
        # Per report cohort (regression) and per source dataset (harvard /
        # temple), so mixed-corpus runs are never reported only in aggregate.
        ret.update(_cohort_metrics(
            data_loader, pred, true, groups, agg_mode, metrics, is_binary, nb_classes, task,
            log_writer, head, epoch,
            per_dataset=eval_cfg is None or getattr(eval_cfg, 'per_dataset_metrics', True),
            by_label=is_regression))
        # Case-level scalars are logged by the caller (train_loop) under ``head``;
        # log the per-window scalars + detailed report here under ``{head}_window``
        # (regression scalars all go to train_loop's per-metric plots).
        if log_writer is not None and head is not None:
            if not is_regression:
                _log_eval_stats(log_writer, window_ret, head=f"{head}_window", epoch=epoch)
            if window_report is not None:
                _log_detailed_report(
                    log_writer, window_report, f"{head}_window", epoch, eval_cfg)

    if multitask:
        if abnormal_prob.shape[1] == 1 and np.isfinite(abnormal_true).all():
            ret.update(_abnormal_metrics(abnormal_prob, abnormal_true, groups, agg_mode))
        else:
            ret.update(_multitask_class_metrics(abnormal_prob, abnormal_true, groups, agg_mode,
                                                criterion.class_names))
    ret.update({key: meter.global_avg for key, meter in metric_logger.meters.items()
                if key in ('data_time_sec', 'step_time_sec', 'host_compute_time_sec',
                           'gpu_compute_time_sec') or key.endswith('_loss')})
    ret['samples_processed'] = step_timer.samples_processed * utils.get_world_size()
    if drop_abs_n:
        # channel_drop eval_consistency: windows scored with a random drop.
        ret['channel_drop_window_mae'] = drop_abs_sum / drop_abs_n
    if drop_cons_n:
        ret['channel_drop_consistency'] = drop_cons_sum / drop_cons_n

    if primary_report is not None and log_writer is not None and head is not None:
        _log_detailed_report(log_writer, primary_report, head, epoch, eval_cfg)

    return ret


COHORTS = ("normal", "abnormal", "unlabelled")


ABNORMAL_METRICS = ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy")


def _abnormal_metrics(prob, true, groups, agg_mode) -> Dict[str, float]:
    """Normal/abnormal classification metrics of a multi-task head:
    ``abnormal_*`` per case (windows pooled by ``agg_mode`` on the probability)
    when the windows carry case ids, and ``window_abnormal_*`` per window.
    Probabilities are thresholded at 0.5 for the accuracies."""
    mode = agg_mode if agg_mode in ('mean', 'median', 'max', 'vote', 'entropy') else 'none'
    ret, _, window_ret, _, aggregated = _window_and_case_metrics(
        prob, true, groups, mode, list(ABNORMAL_METRICS), True, 1, False, TASK_CLASSIFICATION)
    out = {f'window_abnormal_{k}': v for k, v in window_ret.items()}
    out.update({f'abnormal_{k}': v for k, v in (ret if aggregated else window_ret).items()})
    return out


def _multitask_class_metrics(prob, true, groups, agg_mode, names) -> Dict[str, float]:
    """Classification metrics of a multi-task head with partly unknown labels
    (``data.multitask_targets``; NaN = unknown). Column 0 is the normal/abnormal
    status: :func:`_abnormal_metrics` over the windows whose status is known.
    Every further column is one diagnosis group: per recording (the mean
    probability of its windows when the windows carry case ids, else per
    window), ``pathology_<group>_{roc_auc,pr_auc}`` over the recordings whose
    label is known, when both classes occur; ``pathology_macro_*`` is their mean
    and ``pathology_n_groups`` how many groups were scored. A class named
    ``<prefix>/<name>`` with another prefix (``reference/outside``, the gate of
    the healthy-anchored head) is reported as ``<prefix>_<name>_*`` and stays
    out of the macro mean."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    out: Dict[str, float] = {}
    groups = list(groups) if groups is not None else []
    known = np.isfinite(true[:, 0])
    if known.sum() >= 2 and len(np.unique(true[known, 0])) == 2:
        g = [groups[i] for i in np.flatnonzero(known)] if len(groups) == len(true) else []
        out.update(_abnormal_metrics(prob[known, :1], true[known, :1], g, agg_mode))
    aucs, aps = [], []
    for k in range(1, prob.shape[1]):
        prefix, _, name = (names[k] if names and k < len(names) else f"class_{k}").rpartition("/")
        prefix = prefix or "pathology"
        m = np.isfinite(true[:, k])
        if not m.any():
            continue
        p, t = prob[m, k], true[m, k]
        if len(groups) == len(true):
            df = pd.DataFrame({"case": np.asarray(groups, dtype=object)[m], "p": p, "t": t})
            agg = df.groupby("case", sort=False).agg(p=("p", "mean"), t=("t", "first"))
            p, t = agg.p.to_numpy(), agg.t.to_numpy()
        t = (t >= 0.5).astype(int)
        if len(np.unique(t)) < 2:
            continue
        auc, ap = float(roc_auc_score(t, p)), float(average_precision_score(t, p))
        out[f"{prefix}_{name}_roc_auc"], out[f"{prefix}_{name}_pr_auc"] = auc, ap
        out[f"{prefix}_{name}_n_pos"] = int(t.sum())
        if prefix == "pathology":
            aucs.append(auc)
            aps.append(ap)
    if aucs:
        out["pathology_macro_roc_auc"] = float(np.mean(aucs))
        out["pathology_macro_pr_auc"] = float(np.mean(aps))
        out["pathology_n_groups"] = len(aucs)
    return out


def _case_labels(data_loader: Any) -> Optional[Dict[str, str]]:
    """``{recording: 'normal' | 'abnormal'}`` for the loader's dataset, from the
    metadata sidecar's TUAB labels; None when unavailable (no labels, non-TUAB)."""
    from labram.data.tuh_metadata import load_label_lookup_for
    from labram.data.window_selection import _leaves
    leaves = _leaves(getattr(data_loader, 'dataset', None))
    root = getattr(leaves[0], 'root', None) if leaves else None
    if not root:
        return None
    try:
        return load_label_lookup_for(root)
    except (OSError, ValueError):
        return None


def _cohort_metrics(data_loader, pred, true, groups, agg_mode, metrics, is_binary,
                    nb_classes, task, log_writer=None, head=None, epoch=None,
                    per_dataset=True, by_label=True) -> Dict[str, float]:
    """Case-level metrics per report cohort and per source dataset.

    * ``{cohort}_*`` for ``normal`` / ``abnormal`` / ``unlabelled`` recordings
      (``label`` in the metadata sidecar; no label = unlabelled), when
      ``by_label`` (regression: the label is not the target);
    * ``{dataset}_*`` and ``{dataset}_{cohort}_*`` per source dataset when
      ``per_dataset`` -- ``harvard`` (HEEDB), ``temple`` (TUH), from the manifest
      row's corpus (``labram/data/dataset_groups.py``).

    Each group is logged under ``{head}_{group}``. Groups with fewer than two
    cases are skipped; cases are recordings (``evaluation.agg_case_by``)."""
    from labram.data.dataset_groups import UNKNOWN, dataset_lookup
    labels = _case_labels(data_loader) if by_label else None
    datasets = dataset_lookup(getattr(data_loader, 'dataset', None)) if per_dataset else {}
    if not labels and not datasets:
        return {}
    case_pred, case_true = utils.aggregate_windows(
        pred, true, groups, agg_mode, is_binary, is_regression=task == TASK_REGRESSION)
    cases = list(dict.fromkeys(groups))                    # first-appearance order
    cohort = (np.array([_cohort_of(labels.get(c)) for c in cases]) if labels else None)
    source = (np.array([datasets.get(c, UNKNOWN) for c in cases]) if datasets else None)
    out: Dict[str, float] = {}

    def score(name, mask):
        if mask.sum() < 2:
            return
        scores, _ = _metrics_and_report(case_pred[mask], case_true[mask], metrics, is_binary,
                                        nb_classes, False, task)
        scores['n_cases'] = int(mask.sum())
        out.update({f'{name}_{k}': v for k, v in scores.items()})
        if log_writer is not None and head is not None:
            _log_eval_stats(log_writer, scores, head=f"{head}_{name}", epoch=epoch)

    if cohort is not None:
        for name in COHORTS:
            score(name, cohort == name)
    if source is not None:
        for ds in sorted(set(source)):
            in_ds = source == ds
            score(ds, in_ds)
            if cohort is not None:
                for name in COHORTS:
                    score(f'{ds}_{name}', in_ds & (cohort == name))
    return out


def _log_dataset_breakdown(val_stats, test_stats, train_eval_stats, metric) -> None:
    """One console line per split with the selection metric per dataset and
    per dataset x cohort (``harvard_normal_mae=...``), so mixed-corpus runs
    are readable in the job log without ClearML."""
    groups = ('harvard', 'temple', 'unknown')
    for split, stats in (('TrainEval', train_eval_stats), ('Val', val_stats), ('Test', test_stats)):
        if not stats:
            continue
        parts = [f"{k[:-len(metric) - 1]}={v:.2f}" for k, v in stats.items()
                 if k.endswith(f'_{metric}') and k.split('_', 1)[0] in groups + COHORTS
                 and not k.startswith('window_') and _is_scalar(v)]
        if parts:
            logger.info("%s EEG %s by dataset/cohort: %s", split, metric, "  ".join(sorted(parts)))
        # Multi-task classification: ROC-AUC (positives) of the status and of
        # every diagnosis group, readable in the job log while it runs.
        per_class = [(k[:-len('_roc_auc')], v, stats.get(k.replace('_roc_auc', '_n_pos')))
                     for k, v in stats.items()
                     if k.startswith('pathology_') and k.endswith('_roc_auc')
                     and k != 'pathology_macro_roc_auc' and _is_scalar(v)]
        if per_class or 'abnormal_roc_auc' in stats:
            head = ([f"status={stats['abnormal_roc_auc']:.3f}"] if 'abnormal_roc_auc' in stats else [])
            logger.info("%s ROC-AUC per class: %s", split, "  ".join(
                head + [f"{n[len('pathology_'):]}={v:.3f}" + (f"({int(c)})" if c is not None else "")
                        for n, v, c in per_class]))


def _cohort_of(label) -> str:
    return label if label in ('normal', 'abnormal') else 'unlabelled'


def _is_sharded_loader(data_loader: Any) -> bool:
    """True when ``data_loader`` splits its dataset across ranks (i.e. carries a
    :class:`~torch.utils.data.DistributedSampler`), so each rank sees a shard."""
    sampler = getattr(data_loader, 'sampler', None)
    return isinstance(sampler, torch.utils.data.DistributedSampler)


def _loader_dataset_len(data_loader: Any) -> Optional[int]:
    """Length of the loader's underlying dataset — the count to truncate to
    after gathering, dropping DistributedSampler's equalizing duplicates."""
    dataset = getattr(data_loader, 'dataset', None)
    try:
        return len(dataset) if dataset is not None else None
    except TypeError:  # iterable-style dataset with no __len__
        return None


def _window_and_case_metrics(
    pred: Any,
    true: Any,
    groups: Sequence,
    agg_mode: str,
    metrics: List[str],
    is_binary: bool,
    nb_classes: int,
    detailed: bool,
    task: str = TASK_CLASSIFICATION,
) -> Tuple[Dict[str, float], Optional[Any], Dict[str, float], Optional[Any], bool]:
    """Per-window metrics, plus per-case ones when the windows carry case ids.

    With ``agg_mode != 'none'`` and ``groups`` given, the windows of each case
    (recording/subject) are pooled into one prediction per case. Returns
    ``(primary, primary_report, window, window_report, aggregated)``: the primary
    set is case-level when aggregated, else it is the window-level dict itself.
    """
    window_ret, window_report = _metrics_and_report(
        pred, true, metrics, is_binary, nb_classes, detailed, task)
    if agg_mode == 'none' or not groups:
        return window_ret, window_report, window_ret, window_report, False
    case_pred, case_true = utils.aggregate_windows(
        pred, true, groups, agg_mode, is_binary, is_regression=task == TASK_REGRESSION)
    logger.info("Aggregated %d windows into %d cases (mode=%s)",
                len(groups), len(case_true), agg_mode)
    ret, case_report = _metrics_and_report(
        case_pred, case_true, metrics, is_binary, nb_classes, detailed, task)
    if task == TASK_REGRESSION:
        # Both poolings side by side (``case_mean_*`` / ``case_median_*``) for
        # the per-metric epoch plots, whichever one ``agg_mode`` selects.
        for mode in _REGRESSION_CASE_AGGS:
            p, t = utils.aggregate_windows(pred, true, groups, mode, is_binary, is_regression=True)
            for key, value in utils.regression_metrics_fn(p, t, list(_EPOCH_METRICS)).items():
                ret[f'case_{mode}_{key}'] = value
    return ret, case_report, window_ret, window_report, True


def _metrics_and_report(
    pred: Any,
    true: Any,
    metrics: List[str],
    is_binary: bool,
    nb_classes: int,
    detailed: bool,
    task: str = TASK_CLASSIFICATION,
) -> Tuple[Dict[str, float], Optional[Any]]:
    """Compute the requested ``metrics`` and (when ``detailed``) the full
    report for one set of predictions. Returns ``(scalars, report)``.

    The report is a ``ClassificationReport`` or a ``RegressionReport`` depending on
    the task; both expose ``.scalars``."""
    ret = utils.get_metrics(pred, true, metrics, is_binary, 0.5, task=task)
    report = None
    if detailed:
        if task == TASK_REGRESSION:
            report = utils.regression_report(pred, true, metrics)
        else:
            report = utils.classification_report(pred, true, is_binary, nb_classes, 0.5)
        ret.update(report.scalars)
    return ret, report


# Rate/probability metrics all live on a normalized [0, 1] scale (plus ``loss``,
# which stays O(1)); they share the ``head`` plot.
_LOGGED_EVAL_RATE_KEYS = (
    'accuracy', 'balanced_accuracy', 'f1', 'f1_weighted', 'precision', 'recall',
    'sensitivity', 'specificity', 'pr_auc', 'roc_auc', 'cohen_kappa', 'loss',
    # Regression goodness-of-fit measures, also on a roughly [-1, 1] scale.
    'r2', 'pearson_r', 'spearman_r', 'age_bias_slope',
)
# Regression errors are in the target's units (years for age, so O(10)); they get
# their own ``{head}_err`` plot so they do not flatten the [0, 1] metrics above.
# MSE is not plotted: RMSE carries the same information in years.
_LOGGED_EVAL_ERROR_KEYS = (
    'mae', 'rmse', 'mae_corrected',
    'pred_mean', 'pred_std', 'target_mean', 'target_std',
)
# Confusion-matrix cell counts are raw integers that can reach the thousands
# (>> 1); logged on a separate ``{head}_cm`` plot so they do not flatten the
# normalized metrics above onto a single shared axis.
_LOGGED_EVAL_COUNT_KEYS = ('cm_tn', 'cm_fp', 'cm_fn', 'cm_tp')

_LOGGED_EVAL_KEYS = (
    _LOGGED_EVAL_RATE_KEYS + _LOGGED_EVAL_COUNT_KEYS + _LOGGED_EVAL_ERROR_KEYS)


def _epoch_axis_step(log_writer, epoch):
    """Place an epoch-level metric on the writer's x-axis.

    Returns the epoch unchanged on the absolute axis; on the relative axis it
    becomes the same normalized-progress value the per-iteration series use, so
    the train and val/test curves stay aligned."""
    if log_writer is not None and hasattr(log_writer, 'epoch_step'):
        return log_writer.epoch_step(epoch)
    return epoch


def _log_eval_stats(log_writer, stats, head, epoch):
    if log_writer is None:
        return
    step = _epoch_axis_step(log_writer, epoch)
    for key, value in stats.items():
        if key in _LOGGED_EVAL_RATE_KEYS:
            log_writer.update(**{key: value}, head=head, step=step)
        elif key in _LOGGED_EVAL_COUNT_KEYS:
            log_writer.update(**{key: value}, head=f"{head}_cm", step=step)
        elif key in _LOGGED_EVAL_ERROR_KEYS:
            log_writer.update(**{key: value}, head=f"{head}_err", step=step)


# Regression epoch plots: one plot per metric and window pooling, one series
# per split (train/val/test), x = epoch.
_EPOCH_METRICS = ('mae', 'rmse', 'r2')
_REGRESSION_CASE_AGGS = ('mean', 'median')
_EPOCH_DIAGNOSTIC_KEYS = ('pearson_r', 'age_bias_slope', 'mae_corrected')
_PREDICTION_STAT_KEYS = ('pred_mean', 'pred_std', 'target_mean', 'target_std')


def _is_scalar(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _epoch_loss_terms(stats: dict, term_name: str) -> Dict[str, float]:
    """A split's loss terms: the unweighted ``*_loss`` components plus their
    weighted ``total_loss``, or the single downstream term on the plain path."""
    terms = {k: v for k, v in stats.items()
             if k.endswith('_loss') and not k.startswith('window_') and _is_scalar(v)}
    if 'loss' not in stats:
        return terms
    if terms:
        return {**terms, 'total_loss': stats['loss']}
    return {f'{term_name}_loss': stats['loss']}


def _log_regression_epoch(log_writer, epoch, split_stats, term_name='regression'):
    """Epoch-level regression scalars, plotted per metric across splits.

    ``split_stats`` maps ``train``/``val``/``test`` to that split's epoch stats
    (``None`` skipped). Plots (x = epoch, one series per split):

    * ``loss_epoch``: the total training loss of each split;
    * ``{mae,rmse,r2}_case_mean`` / ``_case_median``: windows pooled per case
      by their mean / median prediction; ``{mae,rmse,r2}_window``: per window;
    * ``pearson_r``, ``age_bias_slope``, ``mae_corrected`` (case level) and
      ``prediction_stats`` (prediction vs target mean/std).
    * ``abnormal_{roc_auc,pr_auc,accuracy,balanced_accuracy}``: the multi-task
      head's normal/abnormal classification per case (val/test).

    The val/test loss terms are added to the per-step ``loss_terms`` plot at
    the end of the epoch (``val_*`` / ``test_*``), next to the per-step
    ``train_*`` series.
    """
    if log_writer is None:
        return
    splits = {name: stats for name, stats in split_stats.items() if stats}
    step = _epoch_axis_step(log_writer, epoch)

    def plot(title, key_for):
        series = {name: stats[key_for(stats)] for name, stats in splits.items()
                  if _is_scalar(stats.get(key_for(stats)))}
        if series:
            log_writer.update(head=title, step=step, **series)

    plot('loss_epoch', lambda st: 'loss')
    for metric in _EPOCH_METRICS:
        for mode in _REGRESSION_CASE_AGGS:
            plot(f'{metric}_case_{mode}', lambda st, m=metric, a=mode: f'case_{a}_{m}')
        # Without case ids the primary metrics are already per window.
        plot(f'{metric}_window',
             lambda st, m=metric: f'window_{m}' if f'window_{m}' in st else m)
    for key in _EPOCH_DIAGNOSTIC_KEYS:
        plot(key, lambda st, k=key: k)
    # Multi-task head: normal/abnormal classification per case (val/test only).
    for metric in ABNORMAL_METRICS:
        plot(f'abnormal_{metric}', lambda st, m=metric: f'abnormal_{m}')
    pred_stats = {f'{name}_{k}': stats[k] for name, stats in splits.items()
                  for k in _PREDICTION_STAT_KEYS if _is_scalar(stats.get(k))}
    if pred_stats:
        log_writer.update(head='prediction_stats', step=step, **pred_stats)
    # step=None: the writer's own step (the end of this epoch's training
    # iterations), so these points line up with the per-step train series.
    for name in ('val', 'test'):
        if name in splits:
            terms = _epoch_loss_terms(splits[name], term_name)
            if terms:
                log_writer.update(head='loss_terms',
                                  **{f'{name}_{k}': v for k, v in terms.items()})


def _log_detailed_report(log_writer, report, head, step, eval_cfg):
    """Push a report's figures to the writer(s): a confusion matrix and ROC/PR
    curves for classification, a predicted-vs-true scatter for regression.
    Scalars are logged separately via ``_log_eval_stats``."""
    if log_writer is None or report is None or eval_cfg is None:
        return
    step = _epoch_axis_step(log_writer, step)
    if isinstance(report, utils.RegressionReport):
        if eval_cfg.log_curves and report.predictions is not None:
            fig = plots.prediction_scatter_figure(
                report.predictions, report.targets,
                metrics={'mae': report.scalars.get('mae'),
                         'r2': report.scalars.get('r2')},
                title=f'{head} predicted vs true')
            log_writer.report_figure(head, fig, step=step, series='pred_vs_true')
        return
    if eval_cfg.log_confusion_matrix and report.matrix is not None:
        log_writer.report_confusion_matrix(
            head, report.matrix, step=step, labels=report.labels)
    if eval_cfg.log_curves:
        if report.roc is not None:
            fpr, tpr = report.roc
            fig = plots.roc_curve_figure(fpr, tpr, report.scalars.get('roc_auc'),
                                         title=f'{head} ROC')
            log_writer.report_figure(head, fig, step=step, series='roc_curve')
        if report.pr is not None:
            rec, prec = report.pr
            fig = plots.pr_curve_figure(rec, prec, report.scalars.get('pr_auc'),
                                        title=f'{head} PR')
            log_writer.report_figure(head, fig, step=step, series='pr_curve')


def train_loop(
    config,  # FinetuneRunConfig
    model: torch.nn.Module,
    model_without_ddp: torch.nn.Module,
    criterion: torch.nn.Module,
    loaders,
    optimizer,
    device: torch.device,
    loss_scaler,
    log_writer,
    ch_names,
    metrics,
    n_parameters: int,
    num_training_steps_per_epoch: int,
    model_ema=None,
    enable_deepspeed: bool = False,
) -> dict:
    """Epoch loop extracted from the runner.

    Returns a summary of the best-epoch metrics (selected by validation
    accuracy): ``max_accuracy`` (val), ``max_accuracy_test``, ``best_epoch`` and
    the full ``best_{train,val,test}_stats`` dicts, plus ``last_epoch`` and the
    ``last_{train,val,test}_stats`` of the final epoch. Callers that don't
    need it (the plain fine-tune runner) simply ignore the return value; the
    cross-validation runner uses it to aggregate metrics across folds.
    """
    import time
    import labram.runs.common as runner_common

    # Recording-level MIL (mil.enabled): bag versions of the epoch and the eval.
    train_epoch_fn, evaluate_fn = train_one_epoch, evaluate
    if getattr(config, 'mil', None) is not None and config.mil.enabled:
        import functools
        from labram.train.train_mil import evaluate_bags, train_one_epoch_bags
        train_epoch_fn = functools.partial(train_one_epoch_bags, mil_cfg=config.mil,
                                           out_dir=config.output.output_dir)
        evaluate_fn = functools.partial(evaluate_bags, mil_cfg=config.mil,
                                        out_dir=config.output.output_dir)

    lr_schedule_values = runner_common.make_lr_schedule(
        config.optimizer, config.trainer, num_training_steps_per_epoch)
    wd_schedule_values = runner_common.make_wd_schedule(
        config.optimizer, config.trainer, num_training_steps_per_epoch)
    if getattr(config, 'mil', None) is not None and config.mil.enabled:
        from labram.train.train_mil import phased_lr_schedule
        lr_schedule_values = phased_lr_schedule(lr_schedule_values, config.mil, config.optimizer,
                                                config.trainer.epochs, num_training_steps_per_epoch)

    # The writer advances once per micro-batch here, so the run spans
    # epochs * steps_per_epoch * update_freq logging steps.
    runner_common.configure_relative_step_axis(
        log_writer, config, num_training_steps_per_epoch,
        steps_per_logged_step=config.trainer.update_freq)

    nb_classes = config.model.nb_classes
    task = getattr(config.model, 'task', TASK_CLASSIFICATION)
    is_regression = task == TASK_REGRESSION
    # A regression head also has a single output, so nb_classes == 1 alone cannot
    # distinguish the two; the task decides.
    is_binary = nb_classes == 1 and not is_regression
    target_stats = getattr(config.model, 'target_stats', None)
    # Model selection metric and its direction: accuracy (higher is better) for
    # classification, MAE (lower is better) for regression.
    select_metric, select_dir = utils.best_metric_for(task, metrics)
    if getattr(config.evaluation, 'select_metric', ''):
        select_metric = config.evaluation.select_metric
        mode = config.evaluation.select_mode
        select_dir = mode if mode in ('max', 'min') else (
            'min' if select_metric in LOWER_IS_BETTER or select_metric.endswith('loss') else 'max')
        logger.info("Best epoch selected on %s (%s)", select_metric, select_dir)
    better = (lambda new, cur: new > cur) if select_dir == 'max' else (lambda new, cur: new < cur)

    # Val/test are scored (and the best epoch selected) with the EMA weights
    # when asked; the raw model keeps training as usual.
    eval_model = model
    if config.evaluation.use_ema:
        if model_ema is None:
            raise ValueError("evaluation.use_ema requires optimizer.model_ema")
        eval_model = model_ema.ema
        logger.info("Evaluating val/test with the EMA weights (decay=%s)",
                    config.optimizer.model_ema_decay)

    logger.info(f"Start training for {config.trainer.epochs} epochs")
    start_time = time.time()
    best_val = float('-inf') if select_dir == 'max' else float('inf')
    best_test = 0.0
    best_epoch = -1
    best_val_stats: dict = {}
    best_test_stats: dict = {}
    best_test_set_stats: dict = {}       # name -> stats at the best epoch
    last_test_set_stats: dict = {}
    best_train_stats: dict = {}
    best_train_eval_stats: dict = {}
    last_epoch = -1
    last_train_stats: dict = {}
    last_val_stats: dict = {}
    last_test_stats: dict = {}
    last_train_eval_stats: dict = {}
    train_eval_loader = getattr(loaders, 'train_eval', None)
    if config.trainer.start_epoch > 0 and config.output.output_dir:
        # Resuming (e.g. after a spot interruption): restore the best epoch so
        # far, so selection and the final summary cover every epoch.
        state = utils.load_train_state(config.output.output_dir)
        if state:
            best_val, best_test, best_epoch = state["best_val"], state["best_test"], state["best_epoch"]
            best_val_stats, best_test_stats = state["best_val_stats"], state["best_test_stats"]
            best_train_stats = state["best_train_stats"]
            best_train_eval_stats = state.get("best_train_eval_stats", {})
            best_test_set_stats = state.get("best_test_set_stats", {})
            logger.info("Resumed best-epoch state: best %s val %.4f at epoch %d",
                        select_metric, best_val, best_epoch)

    # Validation selection-metric history for early stopping (restored on resume).
    val_history: List[Optional[float]] = []
    if config.trainer.start_epoch > 0 and config.output.output_dir:
        val_history = list((utils.load_train_state(config.output.output_dir) or {})
                           .get("val_history", []))
    stopped_early = False
    for epoch in range(config.trainer.start_epoch, config.trainer.epochs):
        epoch_timer = utils.PhaseTimer(device)
        # Reshuffle (and, for RecordingSubsetSampler / the age-bin sampler,
        # redraw) every epoch -- also on one GPU, where the DistributedSampler
        # would otherwise repeat epoch 0's order every epoch.
        if hasattr(loaders.train.sampler, 'set_epoch'):
            loaders.train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * config.trainer.update_freq)

        # model.encoder.probe_epochs: a foreign encoder stays frozen for the first
        # epochs (only readout, head and pool train), then is released.
        probe_model = getattr(model, 'module', model)
        probe_epochs = int(getattr(getattr(config.model, 'encoder', None), 'probe_epochs', 0) or 0)
        if probe_epochs > 0 and hasattr(probe_model, 'set_encoder_trainable'):
            probe_model.set_encoder_trainable(epoch >= probe_epochs)
            if epoch < probe_epochs:
                logger.info("Epoch %d: head-only (encoder frozen, model.encoder.probe_epochs=%d)",
                            epoch, probe_epochs)

        train_timer = utils.PhaseTimer(device)
        window_phase = (getattr(config, 'mil', None) is not None and config.mil.enabled
                        and epoch < config.mil.window_epochs)
        if getattr(config, 'mil', None) is not None and config.mil.enabled:
            from labram.train.train_mil import set_head_lr_scale
            set_head_lr_scale(optimizer, not window_phase)
        if window_phase:
            # Phased MIL schedule: window-level age training (encoder + head, like
            # E2L) on loaders.train_windows; the LR / WD schedule of this epoch is
            # resampled onto that loader's step count.
            wl = loaders.train_windows
            if hasattr(wl.sampler, 'set_epoch'):
                wl.sampler.set_epoch(epoch)
            n_w = max(1, len(wl) // config.trainer.update_freq)
            lo, hi = epoch * num_training_steps_per_epoch, (epoch + 1) * num_training_steps_per_epoch

            def _resample(values):
                if values is None:
                    return None
                seg = np.asarray(values[lo:hi], dtype=float)
                return np.interp(np.linspace(0, len(seg) - 1, n_w), np.arange(len(seg)), seg)
            logger.info("MIL epoch %d: window-level phase (%d steps)", epoch, n_w)
            train_stats = train_one_epoch(
                model, criterion, wl, optimizer, device, epoch, loss_scaler,
                trainer_cfg=config.trainer, optim_cfg=config.optimizer,
                num_training_steps_per_epoch=n_w, model_ema=model_ema,
                log_writer=None,           # the step axis counts bag steps
                start_steps=0, lr_schedule_values=_resample(lr_schedule_values),
                wd_schedule_values=_resample(wd_schedule_values),
                ch_names=ch_names, is_binary=is_binary, eval_cfg=config.evaluation,
                nb_classes=nb_classes, task=task, target_stats=target_stats,
                logging_cfg=config.logging, metrics=metrics,
                mixup_cfg=getattr(config, 'mixup', None),
                augment_cfg=getattr(config, 'augment', None),
                channel_drop_cfg=getattr(config, 'channel_drop', None),
            )
        else:
            train_stats = train_epoch_fn(
                model, criterion, loaders.train, optimizer,
                device, epoch, loss_scaler,
                trainer_cfg=config.trainer,
                optim_cfg=config.optimizer,
                num_training_steps_per_epoch=num_training_steps_per_epoch,
                model_ema=model_ema,
                log_writer=log_writer,
                start_steps=epoch * num_training_steps_per_epoch,
                lr_schedule_values=lr_schedule_values,
                wd_schedule_values=wd_schedule_values,
                ch_names=ch_names,
                is_binary=is_binary,
                eval_cfg=config.evaluation,
                nb_classes=nb_classes,
                task=task,
                target_stats=target_stats,
                logging_cfg=config.logging,
                metrics=metrics,
                mixup_cfg=getattr(config, 'mixup', None),
                augment_cfg=getattr(config, 'augment', None),
                channel_drop_cfg=getattr(config, 'channel_drop', None),
            )
        train_timing = utils.timing_stats(
            'train', train_timer.elapsed(), int(train_stats.get('samples_processed', 0)))

        # Periodic/rolling per-epoch checkpoints are skipped when only the final
        # model is wanted (see the post-loop save below).
        checkpoint_timer = utils.PhaseTimer(device)
        if config.output.output_dir and config.output.save_ckpt and not config.output.save_only_final_model:
            utils.save_model(
                output_cfg=config.output, trainer_cfg=config.trainer,
                model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler,
                epoch=epoch, model_ema=model_ema,
                enable_deepspeed=enable_deepspeed)
        checkpoint_timing = utils.timing_stats('checkpoint', checkpoint_timer.elapsed())

        if loaders.val is not None:
            validation_timer = utils.PhaseTimer(device)
            val_stats = evaluate_fn(loaders.val, eval_model, device, header='Val:',
                                 ch_names=ch_names, metrics=metrics, is_binary=is_binary,
                                 nb_classes=nb_classes, eval_cfg=config.evaluation,
                                 log_writer=log_writer, head='val', epoch=epoch,
                                 task=task, target_stats=target_stats,
                                 loss_cfg=config.loss, logging_cfg=config.logging,
                                 criterion=criterion,
                                 channel_drop_cfg=getattr(config, 'channel_drop', None))
            validation_timing = utils.timing_stats(
                'validation', validation_timer.elapsed(),
                int(val_stats.get('samples_processed', 0)))
            unit = '' if is_regression else '%'
            logger.info(f"Val EEG {select_metric}: {val_stats[select_metric]:.2f}{unit}")
            test_stats, test_timing = {}, {}
            if loaders.test is not None:      # a cohort may have no test split
                test_timer = utils.PhaseTimer(device)
                test_stats = evaluate_fn(loaders.test, eval_model, device, header='Test:',
                                      ch_names=ch_names, metrics=metrics, is_binary=is_binary,
                                      nb_classes=nb_classes, eval_cfg=config.evaluation,
                                      log_writer=log_writer, head='test', epoch=epoch,
                                      task=task, target_stats=target_stats,
                                      loss_cfg=config.loss, logging_cfg=config.logging,
                                      criterion=criterion,
                                      channel_drop_cfg=getattr(config, 'channel_drop', None))
                test_timing = utils.timing_stats(
                    'test', test_timer.elapsed(), int(test_stats.get('samples_processed', 0)))
                logger.info(f"Test EEG {select_metric}: {test_stats[select_metric]:.2f}{unit}")
            def score_test_sets():
                # Named extra test sets (evaluation.test_sets), scored like test.
                out = {}
                for set_name, set_loader in (getattr(loaders, 'test_sets', None) or {}).items():
                    out[set_name] = evaluate_fn(
                        set_loader, eval_model, device, header=f'Test[{set_name}]:',
                        ch_names=ch_names, metrics=metrics, is_binary=is_binary,
                        nb_classes=nb_classes, eval_cfg=config.evaluation,
                        log_writer=log_writer, head=f'test_{set_name}', epoch=epoch,
                        task=task, target_stats=target_stats,
                        loss_cfg=config.loss, logging_cfg=config.logging,
                        criterion=criterion,
                        channel_drop_cfg=getattr(config, 'channel_drop', None))
                    logger.info(f"Test[{set_name}] EEG {select_metric}: "
                                f"{out[set_name][select_metric]:.2f}{unit}")
                return out

            # Every evaluation.test_sets_every epochs and on the last one; a new
            # best-val epoch in between is scored too (test_sets_at_best) so the
            # best-epoch numbers always come from the selected model.
            sets_every = max(1, int(getattr(config.evaluation, 'test_sets_every', 1) or 1))
            set_stats = (score_test_sets() if (epoch + 1) % sets_every == 0
                         or epoch + 1 == config.trainer.epochs else {})
            train_eval_stats, train_eval_timing = {}, {}
            every = max(1, int(getattr(config.evaluation, 'train_eval_every', 1) or 1))
            if train_eval_loader is not None and (
                    (epoch + 1) % every == 0 or epoch + 1 == config.trainer.epochs):
                # A fixed sample of training recordings, scored like val/test.
                train_eval_timer = utils.PhaseTimer(device)
                train_eval_stats = evaluate_fn(
                    train_eval_loader, eval_model, device, header='TrainEval:',
                    ch_names=ch_names, metrics=metrics, is_binary=is_binary,
                    nb_classes=nb_classes, eval_cfg=config.evaluation,
                    log_writer=log_writer, head='train_eval', epoch=epoch,
                    task=task, target_stats=target_stats,
                    loss_cfg=config.loss, logging_cfg=config.logging, criterion=criterion,
                    channel_drop_cfg=getattr(config, 'channel_drop', None))
                train_eval_timing = utils.timing_stats(
                    'train_eval', train_eval_timer.elapsed(),
                    int(train_eval_stats.get('samples_processed', 0)))
                logger.info(f"TrainEval EEG {select_metric}: "
                            f"{train_eval_stats[select_metric]:.2f}{unit}")
            _log_dataset_breakdown(val_stats, test_stats, train_eval_stats, select_metric)

            if (better(val_stats[select_metric], best_val) and not set_stats
                    and getattr(config.evaluation, 'test_sets_at_best', True)):
                set_stats = score_test_sets()
            if better(val_stats[select_metric], best_val):
                best_val = val_stats[select_metric]
                if config.output.output_dir and config.output.save_ckpt and not config.output.save_only_final_model:
                    utils.save_model(
                        output_cfg=config.output, trainer_cfg=config.trainer,
                        model=model, model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler,
                        epoch="best", model_ema=model_ema,
                        enable_deepspeed=enable_deepspeed)
                best_test = test_stats.get(select_metric, float("nan"))
                best_epoch = epoch
                best_val_stats = dict(val_stats)
                best_test_stats = dict(test_stats)
                best_test_set_stats = {k: dict(v) for k, v in set_stats.items()}
                best_train_stats = dict(train_stats)
                if train_eval_stats:      # skipped epochs keep the last scored one
                    best_train_eval_stats = dict(train_eval_stats)
            logger.info(f'Best {select_metric} val: {best_val:.2f}{unit}, '
                        f'test: {best_test:.2f}{unit}')

            if not is_regression:
                _log_eval_stats(log_writer, val_stats, head="val", epoch=epoch)
                if test_stats:
                    _log_eval_stats(log_writer, test_stats, head="test", epoch=epoch)
                if train_eval_stats:
                    _log_eval_stats(log_writer, train_eval_stats, head="train_eval", epoch=epoch)
            last_val_stats, last_test_stats = dict(val_stats), dict(test_stats)
            if set_stats:                 # skipped epochs keep the last scored one
                last_test_set_stats = {k: dict(v) for k, v in set_stats.items()}
            if train_eval_stats:
                last_train_eval_stats = dict(train_eval_stats)
            val_history.append(float(val_stats[select_metric]))

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         **{f'val_{k}': v for k, v in val_stats.items()},
                         **{f'test_{k}': v for k, v in test_stats.items()},
                         **{f'test_{n}_{k}': v for n, st in set_stats.items() for k, v in st.items()},
                         **{f'train_eval_{k}': v for k, v in train_eval_stats.items()},
                         'epoch': epoch, 'n_parameters': n_parameters,
                         **train_timing, **checkpoint_timing,
                         **validation_timing, **test_timing, **train_eval_timing}
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch, 'n_parameters': n_parameters,
                         **train_timing, **checkpoint_timing}

        last_epoch, last_train_stats = epoch, dict(train_stats)
        if is_regression:
            # Per-metric plots (MAE/RMSE/R², mean- and median-pooled per case,
            # and per window) with train/val/test as series, plus the val/test
            # loss terms.
            has_eval = loaders.val is not None
            _log_regression_epoch(
                log_writer, epoch,
                {'train': train_stats,
                 'train_eval': last_train_eval_stats if has_eval else None,
                 'val': last_val_stats if has_eval else None,
                 'test': last_test_stats if has_eval else None},
                term_name=downstream_term_name(task))

        epoch_timing = {
            **utils.timing_stats('epoch', epoch_timer.elapsed()),
            **utils.timing_stats('run_elapsed', time.time() - start_time),
        }
        log_stats.update(epoch_timing)
        utils.log_timing_stats(log_writer, {k: v for k, v in log_stats.items()
                                             if k.endswith('_time_sec') or k.endswith('_samples_per_sec')}, epoch)

        if log_writer is not None and config.output.output_dir and utils.is_main_process():
            log_writer.flush()
        runner_common.append_log_line(config.output, log_stats)
        if config.output.output_dir and utils.is_main_process():
            utils.save_train_state(config.output.output_dir, {
                "epoch": epoch, "best_val": best_val, "best_test": best_test,
                "best_epoch": best_epoch, "best_val_stats": best_val_stats,
                "best_test_stats": best_test_stats, "best_train_stats": best_train_stats,
                "best_test_set_stats": best_test_set_stats,
                "best_train_eval_stats": best_train_eval_stats,
                "val_history": val_history})
        if (config.trainer.early_stopping and loaders.val is not None
                and should_stop(val_history, patience=config.trainer.early_stopping_patience,
                                min_delta=config.trainer.early_stopping_min_delta,
                                warmup_epochs=config.optimizer.warmup_epochs,
                                lower_is_better=select_dir != 'max')):
            k = config.trainer.early_stopping_patience
            logger.info("Early stopping after epoch %d: %s val did not improve by %g over the "
                        "last %d epochs (best %.4f at epoch %d)", epoch, select_metric,
                        config.trainer.early_stopping_min_delta, k, best_val, best_epoch)
            stopped_early = True
            break

    # Save the final trained model. Always done at the end; it is the only
    # checkpoint written when save_only_final_model is set.
    if config.output.output_dir and config.output.save_ckpt:
        utils.save_model(
            output_cfg=config.output, trainer_cfg=config.trainer,
            model=model, model_without_ddp=model_without_ddp,
            optimizer=optimizer, loss_scaler=loss_scaler,
            epoch="final", model_ema=model_ema,
            enable_deepspeed=enable_deepspeed)

    runner_common.print_training_time(start_time)

    # No epoch ever improved (e.g. no val loader), so report 0.0 rather than the
    # +/-inf sentinel the comparison started from.
    if best_epoch < 0:
        best_val = best_test = 0.0

    return {
        # Legacy key names, kept so eval/cv_aggregation.py and the ClearML summary
        # tables keep working unchanged; for regression they hold the selection
        # metric (MAE), not an accuracy.
        "max_accuracy": best_val,
        "max_accuracy_test": best_test,
        # Task-neutral aliases, plus the metric's identity so a reader knows what
        # the numbers above actually are.
        "best_metric": best_val,
        "best_metric_test": best_test,
        "best_metric_name": select_metric,
        "best_metric_direction": select_dir,
        "task": task,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "val_history": val_history,
        "best_val_stats": best_val_stats,
        "best_test_stats": best_test_stats,
        "best_test_set_stats": best_test_set_stats,
        "best_train_stats": best_train_stats,
        "best_train_eval_stats": best_train_eval_stats,
        # The final epoch's metrics, for the best-vs-last summary tables.
        "last_epoch": last_epoch,
        "last_train_stats": last_train_stats,
        "last_val_stats": last_val_stats,
        "last_test_stats": last_test_stats,
        "last_test_set_stats": last_test_set_stats,
        "last_train_eval_stats": last_train_eval_stats,
    }

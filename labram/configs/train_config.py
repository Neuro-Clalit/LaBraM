from dataclasses import dataclass, field
from typing import List

from labram.configs.base_configs import ConfigBase
from labram.configs.defaults import (
    DEFAULT_TOKENIZER_MODEL,
    DEFAULT_AUTO_RESUME,
    DEFAULT_OUTPUT_APPEND_TIMESTAMP,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLEARML_APPEND_TIMESTAMP,
    DEFAULT_CLEARML_ARTIFACT_NAME,
    DEFAULT_CLEARML_AUTO_CONNECT_FRAMEWORKS,
    DEFAULT_CLEARML_CONTINUE_LAST_TASK,
    DEFAULT_CLEARML_ENABLED,
    DEFAULT_CLEARML_OFFLINE,
    DEFAULT_CLEARML_OUTPUT_URI,
    DEFAULT_CLEARML_PROJECT_NAME,
    DEFAULT_CLEARML_TASK_NAME,
    DEFAULT_CLEARML_UPLOAD_MODEL_ARTIFACT,
    DEFAULT_DEVICE,
    DEFAULT_DIST_EVAL,
    DEFAULT_DIST_ON_ITP,
    DEFAULT_DIST_URL,
    DEFAULT_EVAL_AGG_CASE_BY,
    DEFAULT_EVAL_AGG_WINDOWS,
    DEFAULT_EVAL_DETAILED_METRICS,
    DEFAULT_EVAL_LOG_CONFUSION_MATRIX,
    DEFAULT_EVAL_LOG_CURVES,
    DEFAULT_EVAL_LOG_GRAD_COMPONENTS,
    DEFAULT_EVAL_LOG_GRAD_FREQ,
    DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    DEFAULT_LOCAL_RANK,
    DEFAULT_LOG_DATA_SPLIT,
    DEFAULT_LOG_DIR,
    DEFAULT_LOG_MODEL_GRAPH,
    DEFAULT_MODEL_GRAPH_FORMAT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PRETRAIN_EPOCHS,
    DEFAULT_PRETRAIN_SAVE_CKPT_FREQ,
    DEFAULT_RELATIVE_LOSS_COMPONENTS,
    DEFAULT_RELATIVE_STEP_AXIS,
    DEFAULT_RELATIVE_STEP_SCALE,
    DEFAULT_PRECISE_CUDA_TIMING,
    DEFAULT_RESUME,
    DEFAULT_SAVE_CKPT,
    DEFAULT_SAVE_ONLY_FINAL_MODEL,
    DEFAULT_SEED,
    DEFAULT_START_EPOCH,
    DEFAULT_STOP_DELAY_MINUTES,
    DEFAULT_STOP_INSTANCE_ON_FINISH,
    DEFAULT_STOP_METHOD,
    DEFAULT_UPDATE_FREQ,
    DEFAULT_WORLD_SIZE,
)


@dataclass
class TrainerConfig(ConfigBase):
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_PRETRAIN_EPOCHS
    start_epoch: int = DEFAULT_START_EPOCH
    gradient_accumulation_steps: int = DEFAULT_GRADIENT_ACCUMULATION_STEPS
    update_freq: int = DEFAULT_UPDATE_FREQ
    disable_eval_during_finetuning: bool = False
    debug: bool = False
    disable_weight_decay_on_rel_pos_bias: bool = False
    eval: bool = False
    enable_deepspeed: bool = False
    debug_samples: int = 16
    # Stop when the validation selection metric has not improved over the last
    # early_stopping_patience epochs by at least early_stopping_min_delta;
    # never checked during warm-up or the first patience-1 epochs after it
    # (labram/train/early_stopping.py). Off by default.
    early_stopping: bool = False
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.0
    # Fine-tune only. When > 0, the effective batch per optimizer step, kept
    # the same whatever the number of GPUs: batch_size becomes the per-GPU cap
    # and per-GPU batch / update_freq are derived from it
    # (labram/runs/common.py::resolve_global_batch), so a recipe tuned on one
    # GPU keeps its LR and schedule on N GPUs. 0 = batch_size is per GPU and the
    # effective batch is batch_size x update_freq x GPUs.
    global_batch_size: int = 0


@dataclass
class OutputConfig(ConfigBase):
    output_dir: str = DEFAULT_OUTPUT_DIR
    log_dir: str = DEFAULT_LOG_DIR
    resume: str = DEFAULT_RESUME
    auto_resume: bool = DEFAULT_AUTO_RESUME
    # Append the run's timestamp to output_dir and log_dir (``<dir>_YYYYmmdd_
    # HHMMSS_fff``) so every run writes to a fresh directory. Skipped when
    # resuming; switched off once applied so a saved run_config never re-stamps.
    append_timestamp: bool = DEFAULT_OUTPUT_APPEND_TIMESTAMP
    save_ckpt: bool = DEFAULT_SAVE_CKPT
    save_ckpt_freq: int = DEFAULT_PRETRAIN_SAVE_CKPT_FREQ
    # Skip periodic/rolling per-epoch checkpoints; save only the final model.
    save_only_final_model: bool = DEFAULT_SAVE_ONLY_FINAL_MODEL


@dataclass
class ClearMLConfig(ConfigBase):
    """ClearML experiment-tracking settings (opt-in via ``enabled``).

    When enabled, rank 0 initializes a ClearML ``Task`` and metrics are mirrored
    there alongside TensorBoard. ClearML is an optional dependency; if it is not
    installed the run continues with a warning and TensorBoard-only logging.
    """
    enabled: bool = DEFAULT_CLEARML_ENABLED
    project_name: str = DEFAULT_CLEARML_PROJECT_NAME
    task_name: str = DEFAULT_CLEARML_TASK_NAME
    # Append a millisecond-precision timestamp to the task name at init time so
    # each run is uniquely named (and sortable) in the ClearML UI.
    append_timestamp: bool = DEFAULT_CLEARML_APPEND_TIMESTAMP
    tags: List[str] = field(default_factory=list)
    output_uri: str = DEFAULT_CLEARML_OUTPUT_URI
    offline: bool = DEFAULT_CLEARML_OFFLINE
    continue_last_task: bool = DEFAULT_CLEARML_CONTINUE_LAST_TASK
    auto_connect_frameworks: bool = DEFAULT_CLEARML_AUTO_CONNECT_FRAMEWORKS
    # When set, the final/best checkpoint is explicitly registered as a ClearML
    # OutputModel at the end of training so it is uploaded to ``output_uri``
    # (e.g. an S3 bucket) rather than relying solely on framework auto-capture.
    upload_model_artifact: bool = DEFAULT_CLEARML_UPLOAD_MODEL_ARTIFACT
    artifact_name: str = DEFAULT_CLEARML_ARTIFACT_NAME


@dataclass
class LoggingConfig(ConfigBase):
    """Logging / experiment-artifact options that are independent of the metric
    backend.

    Groups the "what to log" toggles for the run's diagnostic artifacts:
    the model graph visualization (colored by frozen/trainable layers) and the
    train/val/test data-split record. The metric backend itself (TensorBoard /
    ClearML) is configured separately in :class:`ClearMLConfig` / ``output.log_dir``.

    ``relative_loss_components`` and ``relative_step_axis`` make the reported
    metrics **scale-free** (see ``docs/logging_clearml.md``):

    * ``relative_loss_components`` — per-component losses and per-component
      gradient norms are reported as their *share of the component total*
      (``<name>_loss_rel`` in ``[0, 1]``, summing to 1) **instead of** their raw
      magnitudes. The total loss itself stays absolute.
    * ``relative_step_axis`` — every metric is plotted against normalized
      training progress (0 -> ``relative_step_scale`` over the whole run)
      **instead of** the raw global iteration, so runs with different dataset
      sizes, batch sizes or epoch counts overlay on a common x-axis.

    Set either to ``False`` to fall back to the absolute (pre-relative) logging.
    """
    log_model_graph: bool = DEFAULT_LOG_MODEL_GRAPH
    model_graph_format: str = DEFAULT_MODEL_GRAPH_FORMAT  # svg (vector) | png
    log_data_split: bool = DEFAULT_LOG_DATA_SPLIT
    relative_loss_components: bool = DEFAULT_RELATIVE_LOSS_COMPONENTS
    relative_step_axis: bool = DEFAULT_RELATIVE_STEP_AXIS
    # Number of x-axis units the full run spans when relative_step_axis is on.
    relative_step_scale: int = DEFAULT_RELATIVE_STEP_SCALE
    # CUDA events provide exact kernel timings but add profiling work. They are
    # off by default; ordinary timing never synchronizes after every batch.
    precise_cuda_timing: bool = DEFAULT_PRECISE_CUDA_TIMING


@dataclass
class ShutdownConfig(ConfigBase):
    """Optionally stop the (EC2) machine after training finishes.

    When ``stop_instance_on_finish`` is set, the rank-0 process waits
    ``stop_delay_minutes`` (leaving a window to cancel / inspect) and then stops
    the instance. ``stop_method`` selects how: ``ec2`` issues a boto3
    ``stop_instances`` call for the instance's own id (read from EC2 IMDS);
    ``os`` runs ``shutdown -h`` locally. See ``labram/utils/shutdown.py``.
    """
    stop_instance_on_finish: bool = DEFAULT_STOP_INSTANCE_ON_FINISH
    stop_delay_minutes: int = DEFAULT_STOP_DELAY_MINUTES
    stop_method: str = DEFAULT_STOP_METHOD


@dataclass
class EvaluationConfig(ConfigBase):
    """Detailed evaluation metrics + per-case window aggregation.

    ``detailed_metrics`` turns on the richer classification report (confusion
    matrix, F1, sensitivity/specificity, ROC/PR AUC) for train/val/test;
    ``log_confusion_matrix`` / ``log_curves`` additionally push the matrix and
    ROC/PR curves to TensorBoard / ClearML. ``log_grad_components`` logs the
    per-loss-component gradient norms every ``log_grad_freq`` steps.

    ``agg_windows`` selects how the per-window predictions of one EEG case are
    pooled into a single per-case prediction, and ``agg_case_by`` whether a
    "case" is a recording/session or a subject. This applies to the val/test
    evaluation of *every* epoch of a fine-tune, not only eval-only runs: case
    metrics become the primary set and per-window metrics are mirrored under
    ``window_*``. It requires the eval dataset to emit per-window case ids
    (``enable_window_ids``); when it cannot, a warning is logged and evaluation
    stays window-level.
    """
    detailed_metrics: bool = DEFAULT_EVAL_DETAILED_METRICS
    log_confusion_matrix: bool = DEFAULT_EVAL_LOG_CONFUSION_MATRIX
    log_curves: bool = DEFAULT_EVAL_LOG_CURVES
    log_grad_components: bool = DEFAULT_EVAL_LOG_GRAD_COMPONENTS
    log_grad_freq: int = DEFAULT_EVAL_LOG_GRAD_FREQ
    agg_windows: str = DEFAULT_EVAL_AGG_WINDOWS
    agg_case_by: str = DEFAULT_EVAL_AGG_CASE_BY
    # Score val/test (and select the best epoch) with the EMA weights instead
    # of the raw ones. Requires ``optimizer.model_ema``.
    use_ema: bool = False
    # Report every evaluated split per source dataset as well as overall:
    # ``{dataset}_*`` and ``{dataset}_{normal,abnormal,unlabelled}_*``, where the
    # dataset is the manifest row's corpus family (``harvard`` = HEEDB,
    # ``temple`` = TUH; ``labram/data/dataset_groups.py``).
    per_dataset_metrics: bool = True
    # Evaluate a fixed sample of training recordings every epoch, like val/test
    # (no mixup/augmentation, windows pooled per recording), as split
    # ``train_eval``: up to this many recordings per dataset, each with its
    # first ``data.eval_minutes`` of listed training windows. 0 = off.
    train_eval_recordings: int = 500
    # Score train_eval only every this many epochs (and always on the last).
    train_eval_every: int = 4
    # Batch size of the val / test / train_eval loaders; 0 = 1.5 x trainer.batch_size.
    eval_batch_size: int = 0
    # Named extra test sets, scored wherever the test split is and logged as
    # ``test_<name>`` (``labram/data/test_sets.py``): ``<family>`` = the test
    # split's recordings of one source dataset (``temple`` / ``harvard``), or
    # ``<name>=<path>`` = an external test-only npy cohort scored zero-shot
    # (e.g. ``lemon=/data/datasets/EEG-public/LEMON/cohorts/lemon_v1``), with
    # optional per-set window selection after ``?`` (``trim_start_sec``,
    # ``trim_end_sec``, ``eval_minutes``, ``age_min``, ``age_max``; e.g. TDBRAIN's
    # 2-min files: ``...tdbrain_v1?trim_start_sec=0&trim_end_sec=0&eval_minutes=0&age_min=18``).
    # A set whose data is missing is skipped with a warning.
    test_sets: List[str] = field(default_factory=list)
    # Score the test sets every this many epochs and on the last one (not every
    # epoch: an external cohort adds evaluation time to each epoch it runs) ...
    test_sets_every: int = 5
    # ... and on any epoch that sets a new best val, so the best-epoch numbers
    # (best_test_set_stats) always come from the selected model.
    test_sets_at_best: bool = True
    # Metric that selects the best epoch (and drives early stopping), e.g.
    # "pathology_macro_roc_auc" for a classification-only multi-task run;
    # "" = the task default (accuracy / MAE). select_mode: "max", "min" or
    # "auto" (min for the error metrics and losses, max otherwise).
    select_metric: str = ""
    select_mode: str = "auto"


@dataclass
class MixupConfig(ConfigBase):
    """Mixup for regression fine-tuning (brain age), off by default.

    Each training batch is mixed with a permuted copy of itself,
    ``x = lam * x_i + (1 - lam) * x_j`` with the targets mixed the same way and
    ``lam ~ Beta(alpha, alpha)`` drawn once per batch. No window then belongs to
    a single recording, which is what stops the encoder from learning a
    recording -> age lookup. ``sigma > 0`` turns it into C-Mixup (Yao et al.
    2022): partner ``j`` is drawn with probability ``exp(-(y_i - y_j)^2 /
    (2 sigma^2))``, ``sigma`` in target units (years), so a window is mixed
    with one of similar age. ``prob`` is the fraction of batches mixed.
    """
    enabled: bool = False
    alpha: float = 0.4
    prob: float = 1.0
    sigma: float = 0.0


@dataclass
class AugmentConfig(ConfigBase):
    """Label-preserving EEG augmentations for training (``labram/train/augment.py``),
    off by default. Applied per sample, each with its own probability (``*_prob``;
    0 disables that one), to the training batch before mixup -- never at eval.
    All keep each channel's power spectrum, which carries the age signal.

    * ``hemisphere_flip_prob``: swap left/right homologous electrodes (FP1<->FP2, ...).
    * ``sign_flip_prob``: multiply the sample by -1.
    * ``ft_surrogate_prob``: add a random phase per frequency, shared across
      channels (``ft_phase_noise`` scales it, 1 = uniform over 2 pi).
    * ``channel_dropout_prob``: zero each channel with probability ``channel_dropout_p``.
    * ``time_mask_prob``: zero 1..``time_mask_max_count`` segments of
      ``time_mask_min_sec``..``time_mask_max_sec`` seconds across all channels.

    Device-robustness augmentations (default off, ``*_prob = 0``). Unlike the
    ones above they change amplitude or spectrum on purpose, to imitate other
    recording chains (``docs/chbp_domain_shift.md``):

    * ``gain_prob``: multiply the sample by a gain drawn log-uniformly from
      [``gain_min``, ``gain_max``] (an amplifier / export-scale difference).
    * ``lowpass_prob``: zero-phase order-8 Butterworth low-pass with a cut-off
      drawn uniformly from [``lowpass_min_hz``, ``lowpass_max_hz``].
    * ``highpass_prob``: the same high-pass, cut-off from
      [``highpass_min_hz``, ``highpass_max_hz``].
    """
    enabled: bool = False
    hemisphere_flip_prob: float = 0.5
    sign_flip_prob: float = 0.5
    ft_surrogate_prob: float = 0.5
    ft_phase_noise: float = 1.0
    channel_dropout_prob: float = 0.5
    channel_dropout_p: float = 0.1
    time_mask_prob: float = 0.5
    time_mask_max_count: int = 2
    time_mask_min_sec: float = 0.5
    time_mask_max_sec: float = 1.0
    gain_prob: float = 0.0
    gain_min: float = 0.55
    gain_max: float = 1.8
    lowpass_prob: float = 0.0
    lowpass_min_hz: float = 40.0
    lowpass_max_hz: float = 75.0
    highpass_prob: float = 0.0
    highpass_min_hz: float = 0.1
    highpass_max_hz: float = 1.0


@dataclass
class ChannelDropConfig(ConfigBase):
    """Channel-dropout augmentation with a consistency loss, and per-sample
    handling of missing (all-zero) channels in training and evaluation
    (``labram/train/channel_drop.py``). Off unless ``enabled``.

    * ``channels``: candidate channels to drop; empty = any channel.
    * ``min_drop`` / ``max_drop``: per augmented batch, n ~ U{min..max} of the
      candidates are dropped from every sample.
    * ``prob``: probability that a training batch is augmented; its loss is
      computed on the dropped pass.
    * ``consistency_weight`` (lambda): weight of mean (f_full - f_dropped)^2 on
      the head-input feature, over the samples that lost a channel.
    * ``detach_full``: the all-channels pass is a frozen target (no gradient,
      eval mode).
    * ``eval_consistency``: val/test also report the consistency and the MAE
      with a drop drawn by the same rule (seeded per batch).
    * ``start_epoch``: the augmentation (random drop) starts at this epoch
      (0-based); earlier epochs train on every present channel. Missing
      channels are left out from the first epoch either way.
    """
    enabled: bool = False
    channels: List[str] = field(default_factory=list)
    min_drop: int = 1
    max_drop: int = 1
    prob: float = 0.2
    consistency_weight: float = 1.0
    detach_full: bool = True
    eval_consistency: bool = True
    start_epoch: int = 0



@dataclass
class MILConfig(ConfigBase):
    """Recording-level multiple-instance (bag) training (``labram/train/train_mil.py``,
    ``docs/b1_attention_mil_plan.md``). Off unless ``enabled``.

    A training item is one recording: ``bag_size`` of its windows (drawn at
    random every epoch; ``bag_size_choices`` draws the size per bag), encoded
    by the transformer, pooled by ``pool`` into one recording embedding that
    the existing head reads; the loss is per recording. Val/test bags are all
    of a recording's eval-budget windows (``eval_max_windows`` caps them).
    ``trainer.batch_size`` then counts bags.

    * ``pool``: ``mean`` (M0) | ``gated`` (M1; ``branches > 1`` = M2;
      ``gated=false`` = the original, ungated ABMIL score) |
      ``sigmoid`` (M3) | ``query`` (M4); ``score_input``: what the attention
      scores see -- ``h`` (encoder features), ``q`` (window descriptors) or ``hq``.
    * ``entropy_weight``: ``lambda (log n - H(alpha))`` against attention collapse
      (softmax pools); ``topk_mask_prob``: hide a branch's top window at random.
    * ``head_lr_scale``: LR multiplier of the pool and head over the top
      encoder layer; ``freeze_encoder_epochs``: encoder features under no_grad
      for the first epochs (pool + head only); ``retention_weight``: MSE of the
      window features to those of the initial (frozen) encoder (BridgeMIL).
    * ``descriptor_fit_batches``: training batches used to fit the descriptor
      standardization (stored in the checkpoint) when ``score_input`` uses ``q``.
    * ``save_weights``: write per-window pooling weights of val/test per epoch
      to ``<output_dir>/analysis/``.
    * Phased one-run schedule (the two-step E2L -> MIL recipe inside one job):
      ``window_epochs`` first epochs train window-level age only (encoder +
      head on single windows, like E2L; the pool is not trained), each epoch
      drawing ``window_minutes_per_epoch`` of every training recording, read
      recording by recording and flattened into batches of about
      ``window_batch_size`` windows (``window_batch_size // windows per
      recording`` recordings per step). ``window_bag_repeats`` draws every
      recording that many times per epoch (each a fresh random set of
      ``window_minutes_per_epoch`` of windows), so more recordings share a step
      without less data per epoch: 1.33 min (8 windows) x 4 repeats with batch
      256 = 32 recordings x 8 windows per step, 32 windows per recording per epoch.
    * ``bag_lr`` > 0 gives the bag phase its own LR schedule: the window phase
      then follows a cosine over its ``window_epochs`` only (peak
      ``optimizer.lr``, ``optimizer.warmup_epochs`` warm-up) and the bag epochs
      restart at ``bag_lr`` with ``bag_warmup_epochs`` of linear warm-up and a
      cosine to ``optimizer.min_lr`` (the two-step recipe's second stage).
    * ``window_loss_weight`` adds that weight times the per-window age loss
      (the head on every window's embedding, against its recording's unmixed
      target) to the bag loss in the trained-encoder bag epochs.
    * ``bag_repeats`` draws every training recording that many times per bag
      epoch (fresh windows each time). The next
      ``freeze_encoder_epochs`` train the bag pool with the encoder frozen
      (and the head too when ``freeze_head``), then everything trains on bags.
      ``head_lr_scale`` applies from the first bag epoch. Retention (if any)
      pulls toward the encoder as it was at the end of the window phase.
    * ``age_gap_weight`` adds that weight times the squared covariance between
      the recording target and the prediction error (``losses/regression.py::
      AgeGapCovariancePenalty``) to the bag loss in the trained-encoder bag
      epochs, against old recordings being predicted too young and young ones
      too old. The covariance is a running mean over steps (``age_gap_momentum``)
      and is logged as ``age_gap_cov`` in every bag run, also at weight 0.
    """
    enabled: bool = False
    bag_size: int = 8
    bag_size_choices: List[int] = field(default_factory=list)
    eval_max_windows: int = 0
    pool: str = "gated"
    score_input: str = "h"
    attn_dim: int = 128
    # gated attention (tanh * sigmoid, Ilse et al.'s gated variant); False =
    # the original ABMIL score w^T tanh(V h)
    gated: bool = True
    branches: int = 1
    heads: int = 4
    self_attention: bool = False
    temperature: float = 1.0
    topk_mask_prob: float = 0.0
    dropout: float = 0.1
    time_encoding: bool = False
    entropy_weight: float = 0.01
    head_lr_scale: float = 1.0
    freeze_encoder_epochs: int = 0
    retention_weight: float = 0.0
    descriptor_fit_batches: int = 50
    save_weights: bool = True
    window_epochs: int = 0
    window_minutes_per_epoch: float = 5.0
    window_batch_size: int = 256
    window_bag_repeats: int = 1
    bag_lr: float = 0.0
    bag_warmup_epochs: int = 0
    window_loss_weight: float = 0.0
    bag_repeats: int = 1
    freeze_head: bool = False
    age_gap_weight: float = 0.0
    age_gap_momentum: float = 0.99
    # Handcrafted features of every window next to its class token (labram/layers/window_features.py):
    # "handcrafted" computes spectral / spectrum / time features, band covariances (tangent space) and
    # connectivity of the 19 scalp channels from the model input, projects them to ``feature_dim``
    # (dropout ``feature_dropout``) and joins them to the class token, so the attention scores, the
    # pool and the head read both. Fitted on the windows of ``feature_fit_batches`` training batches.
    window_features: str = "off"
    feature_dim: int = 64
    feature_dropout: float = 0.1
    feature_fit_batches: int = 50
    # Optional blocks added to the window features (labram/layers/window_features.py):
    # "microstates", "aec", "complexity" (fixed, standardised with the rest) and "green"
    # (learned filter-bank covariances, trained with the model).
    feature_extra: List[str] = field(default_factory=list)
    # One vector per recording (slow amplitude dynamics, scripts/make_recording_features.py):
    # the file name of a table in the cohort folder (and in each external test-set folder).
    recording_features: str = ""
    # "layernorm": normalise the feature part of the window vector before it joins the class token
    feature_norm: str = "none"
    # The fixed families of the base vector (empty = all): spectral, bins, time, covariance,
    # connectivity (labram/layers/window_features.py::FAMILIES).
    feature_families: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.enabled:
            return
        if self.window_features not in ("off", "handcrafted"):
            raise ValueError(f"mil.window_features must be off or handcrafted, got {self.window_features!r}")
        if self.feature_dim < 1 or not 0 <= self.feature_dropout < 1 or self.feature_fit_batches < 1:
            raise ValueError("mil.feature_dim >= 1, 0 <= feature_dropout < 1 and feature_fit_batches >= 1 are required")
        if self.feature_norm not in ("none", "layernorm"):
            raise ValueError(f"mil.feature_norm must be none or layernorm, got {self.feature_norm!r}")
        bad_f = set(self.feature_families) - {"spectral", "bins", "time", "covariance", "connectivity"}
        if bad_f:
            raise ValueError(f"mil.feature_families: unknown families {sorted(bad_f)}")
        bad = set(self.feature_extra) - {"microstates", "aec", "complexity", "green"}
        if bad:
            raise ValueError(f"mil.feature_extra: unknown blocks {sorted(bad)}")
        if (self.feature_extra or self.recording_features) and self.window_features == "off":
            raise ValueError("mil.feature_extra / mil.recording_features need mil.window_features=handcrafted")
        if self.pool not in ("mean", "gated", "sigmoid", "query"):
            raise ValueError(f"mil.pool must be mean, gated, sigmoid or query, got {self.pool!r}")
        if self.score_input not in ("h", "q", "hq"):
            raise ValueError(f"mil.score_input must be h, q or hq, got {self.score_input!r}")
        if self.bag_size < 1 or any(k < 1 for k in self.bag_size_choices):
            raise ValueError("mil.bag_size (and bag_size_choices) must be >= 1")
        if self.head_lr_scale <= 0:
            raise ValueError("mil.head_lr_scale must be > 0")
        if (self.window_epochs < 0 or self.window_minutes_per_epoch <= 0 or self.window_batch_size < 1
                or self.window_bag_repeats < 1 or self.bag_repeats < 1 or self.bag_lr < 0
                or self.bag_warmup_epochs < 0 or self.window_loss_weight < 0):
            raise ValueError("mil.window_epochs >= 0, window_minutes_per_epoch > 0, window_batch_size >= 1, "
                             "window_bag_repeats / bag_repeats >= 1, bag_lr / bag_warmup_epochs / "
                             "window_loss_weight >= 0 are required")
        if self.bag_lr > 0 and self.window_epochs < 1:
            raise ValueError("mil.bag_lr (a separate bag-phase LR schedule) needs mil.window_epochs >= 1")
        if self.age_gap_weight < 0 or not 0 <= self.age_gap_momentum < 1:
            raise ValueError("mil.age_gap_weight >= 0 and 0 <= mil.age_gap_momentum < 1 are required")

@dataclass
class CodebookAuxConfig(ConfigBase):
    """Auxiliary codebook losses on the plain fine-tune model (opt-in;
    ``labram/models/codebook_aux.py``). Unlike ``model.codebook_reg`` the model,
    its head and its checkpoints stay those of a normal fine-tune, so this works
    with ``mil``, ``channel_drop`` and the class-token readout.

    The encoder's patch tokens pass through the tokenizer's projection layer,
    its codebook and (for the reconstruction term) its decoder, all frozen:

    * ``embedding_weight`` x the quantization loss: squared distance of each
      projected (L2-normalised) token to its nearest code.
    * ``amplitude_weight`` x the amplitude reconstruction loss: MSE between the
      decoder's output and the std-normalised FFT amplitude of the input patch,
      on the first ``freq_fraction`` of the FFT bins (0.5 = the one-sided
      spectrum, 0-99 Hz). ``freq_band_hz = [lo, hi]`` scores only the bins of
      that band (1 Hz per bin); the target is still standardised over all
      kept bins, the scale the frozen decoder was trained on. Empty = all.

    ``tokenizer_weight`` is a VQNSP checkpoint whose projection layer
    (``encode_task_layer``) was fitted to the encoder the run starts from
    (``scripts/fit_codebook_projection.py``): the released tokenizer's own layer
    does not fit the tokens of ``labram-base``. A term with weight 0 is still
    logged: the quantization loss every step, the reconstruction loss every
    ``monitor_every`` steps (0 = never) without gradient.
    """
    enabled: bool = False
    tokenizer_model: str = DEFAULT_TOKENIZER_MODEL
    tokenizer_weight: str = ''
    amplitude_weight: float = 0.0
    embedding_weight: float = 0.0
    freq_fraction: float = 0.5
    freq_band_hz: List[float] = field(default_factory=list)
    monitor_every: int = 20

    def validate(self) -> None:
        if not self.enabled:
            return
        if not self.tokenizer_weight:
            raise ValueError("codebook_aux.enabled needs codebook_aux.tokenizer_weight "
                             "(see scripts/fit_codebook_projection.py)")
        if self.amplitude_weight < 0 or self.embedding_weight < 0:
            raise ValueError("codebook_aux.amplitude_weight / embedding_weight must be >= 0")
        if self.amplitude_weight == 0 and self.embedding_weight == 0:
            raise ValueError("codebook_aux.enabled needs amplitude_weight > 0 or embedding_weight > 0")
        if not 0 < self.freq_fraction <= 1:
            raise ValueError("codebook_aux.freq_fraction must be in (0, 1]")
        if self.freq_band_hz:
            top = 200 * self.freq_fraction - 1          # highest kept bin, Hz (1 s patches at 200 Hz)
            if (len(self.freq_band_hz) != 2 or not 0 <= self.freq_band_hz[0] < self.freq_band_hz[1]
                    or self.freq_band_hz[1] > top):
                raise ValueError(f"codebook_aux.freq_band_hz must be [lo, hi] with 0 <= lo < hi <= {top:g} "
                                 f"(the kept bins), got {self.freq_band_hz}")
        if self.monitor_every < 0:
            raise ValueError("codebook_aux.monitor_every must be >= 0")


@dataclass
class DistributedConfig(ConfigBase):
    world_size: int = DEFAULT_WORLD_SIZE
    local_rank: int = DEFAULT_LOCAL_RANK
    dist_on_itp: bool = DEFAULT_DIST_ON_ITP
    dist_url: str = DEFAULT_DIST_URL
    device: str = DEFAULT_DEVICE
    seed: int = DEFAULT_SEED
    dist_eval: bool = DEFAULT_DIST_EVAL
    # Multi-GPU (DDP) without typing torchrun: processes per machine, one per
    # GPU; -1 = every visible GPU, 1 = single process. Above 1 the entry point
    # relaunches itself under torchrun (labram/utils/launch.py). Under DDP the
    # val/test/train_eval loaders are always sharded across ranks and gathered
    # back (dist_eval is implied), so no rank repeats the whole evaluation.
    nproc_per_node: int = 1
    # Process-group backend: auto = nccl on CUDA, gloo otherwise.
    backend: str = 'auto'
    # DDP: True tolerates parameters that get no gradient in a step (heads or
    # branches a config does not use) at the cost of an extra graph traversal;
    # False is faster when every trainable parameter is used.
    find_unused_parameters: bool = True
    # Runtime fields — set by setup_environment after init_distributed_mode runs.
    distributed: bool = False
    gpu: int = 0

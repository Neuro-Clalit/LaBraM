# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# Downstream regression criterion selection (e.g. brain-age prediction).
# ---------------------------------------------------------

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from labram.configs.loss_config import LossConfig
from labram.losses.classification import build_classification_criterion
from labram.losses.outputs import LossBreakdown

REGRESSION_LOSSES = ("mse", "l1", "huber", "soft_label")


def downstream_term_name(task: str) -> str:
    """Name of the downstream loss term in logs: ``regression`` or ``classifier``.

    Used on the plain and the codebook-regularized path alike, so a run's
    ``regression_loss`` series compares directly across both; which criterion
    it is (Huber, L1, ...) is in the run config.
    """
    return "regression" if task == "regression" else "classifier"


def soft_label_centers(cfg: LossConfig) -> torch.Tensor:
    """Bin centers in target units (years): ``min, min + width, ..., <= max``."""
    n = int(round((cfg.soft_label_max - cfg.soft_label_min) / cfg.soft_label_bin_width)) + 1
    if n < 2:
        raise ValueError("loss.soft_label_min/max/bin_width give fewer than 2 bins")
    return cfg.soft_label_min + cfg.soft_label_bin_width * torch.arange(n, dtype=torch.float32)


def soft_label_n_bins(cfg: LossConfig) -> int:
    """Head width for ``regression_loss = "soft_label"``."""
    return int(soft_label_centers(cfg).numel())


class SoftLabelRegressionLoss(nn.Module):
    """KL divergence between a Gaussian soft label over age bins and the head's
    softmax (SFCN, Peng et al. 2021).

    The head emits one logit per bin; the target distribution for a window of
    age ``y`` is ``softmax(-(c_k - y)^2 / (2 sigma^2))`` over the bin centers
    ``c_k``. Both are expressed in the loader's normalized target space (the
    centers and sigma are z-scored with ``target_stats``), so the loss sees the
    same ``(B, 1)`` z-scored target as the scalar criteria. ``predict`` turns
    the logits back into a ``(B, 1)`` scalar — the expectation over the bins —
    which the training/eval loops score exactly like a scalar head's output.
    """

    def __init__(self, centers: torch.Tensor, sigma: float):
        super().__init__()
        if sigma <= 0:
            raise ValueError(f"soft-label sigma must be > 0, got {sigma}")
        self.register_buffer("centers", centers.float().reshape(-1))
        self.sigma = float(sigma)

    @property
    def n_bins(self) -> int:
        return int(self.centers.numel())

    def _centers(self, like: torch.Tensor) -> torch.Tensor:
        return self.centers.to(like.device)

    def soft_targets(self, target: torch.Tensor) -> torch.Tensor:
        """``(B, 1)`` or ``(B,)`` targets -> ``(B, n_bins)`` Gaussian soft labels."""
        t = target.float().reshape(-1, 1)
        logits = -(self._centers(t)[None, :] - t) ** 2 / (2 * self.sigma ** 2)
        return torch.softmax(logits, dim=-1)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] != self.n_bins:
            raise ValueError(
                f"soft-label head must emit {self.n_bins} logits, got {logits.shape[-1]}")
        log_p = F.log_softmax(logits.float(), dim=-1)
        q = self.soft_targets(target)
        # KL(q || p), summed over bins, averaged over the batch. Bins whose soft
        # label underflowed to 0 contribute nothing (0 * log 0 := 0).
        kl = torch.where(q > 0, q * (torch.log(q.clamp_min(1e-30)) - log_p), torch.zeros_like(q))
        return kl.sum(-1).mean()

    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected value over the bins: ``(B, n_bins)`` logits -> ``(B, 1)``."""
        p = torch.softmax(logits.float(), dim=-1)
        return (p * self._centers(p)[None, :]).sum(-1, keepdim=True)


BALANCE_MODES = ("none", "inverse", "sqrt_inverse")


def age_balance_weights(train_targets, cfg: LossConfig) -> Tuple[float, float, torch.Tensor]:
    """Per-bin loss weights from the raw (year-valued) train targets.

    Returns ``(low, width, weights)``: bin ``k`` covers
    ``[low + k * width, low + (k + 1) * width)``; targets outside the range
    clamp to the end bins. The density is the window histogram, optionally
    LDS-smoothed; empty bins inherit their smoothed neighbours' density, and
    weights are normalized to mean 1 over the train windows.
    """
    mode = (cfg.balance or "none").lower()
    if mode not in BALANCE_MODES:
        raise ValueError(f"Unknown loss.balance {cfg.balance!r} (expected one of {BALANCE_MODES})")
    if cfg.balance_bin_width <= 0 or cfg.balance_max_weight < 1:
        raise ValueError("loss.balance_bin_width must be > 0 and balance_max_weight >= 1")
    t = torch.as_tensor(train_targets, dtype=torch.float64).reshape(-1)
    if t.numel() == 0:
        raise ValueError("age-balanced loss needs at least one train target")
    width = float(cfg.balance_bin_width)
    low = float(torch.floor(t.min() / width) * width)
    n_bins = int(torch.floor((t.max() - low) / width).item()) + 1
    idx = ((t - low) / width).floor().long().clamp(0, n_bins - 1)
    counts = torch.bincount(idx, minlength=n_bins).double()
    density = counts
    if cfg.balance_lds_sigma > 0:
        s = cfg.balance_lds_sigma / width
        half = int(max(1, round(3 * s)))
        offsets = torch.arange(-half, half + 1, dtype=torch.float64)
        kernel = torch.exp(-offsets ** 2 / (2 * s ** 2))
        kernel = kernel / kernel.sum()
        density = F.conv1d(counts.view(1, 1, -1), kernel.view(1, 1, -1), padding=half).view(-1)
    density = density.clamp_min(float(density[density > 0].min()))
    if mode == "none":
        weights = torch.ones_like(density)
    else:
        weights = 1.0 / density if mode == "inverse" else density.rsqrt()
    weights = weights.clamp(max=float(weights.min()) * cfg.balance_max_weight)
    weights = weights / weights[idx].mean()
    return low, width, weights.float()


class BalancedRegressionLoss(nn.Module):
    """Weights an element-wise mse/l1/huber loss by the target's age bin.

    The criterion sees z-scored targets, so ``target_stats`` maps them back to
    years before the bin lookup. Mixed (mixup) targets are weighted by the bin
    of the mixed age.
    """

    def __init__(self, base: nn.Module, low: float, width: float, weights: torch.Tensor,
                 target_stats: Optional[Tuple[float, float]] = None):
        super().__init__()
        if getattr(base, "reduction", None) != "none":
            raise ValueError("BalancedRegressionLoss needs a base loss with reduction='none'")
        self.base = base
        self.low, self.width = float(low), float(width)
        self.target_stats = target_stats
        self.register_buffer("weights", weights.float().reshape(-1))

    def sample_weights(self, target: torch.Tensor) -> torch.Tensor:
        years = target.float()
        if self.target_stats is not None:
            mean, std = self.target_stats
            years = years * std + mean
        idx = ((years - self.low) / self.width).floor().long().clamp(0, self.weights.numel() - 1)
        return self.weights.to(target.device)[idx]

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per_elem = self.base(output, target)
        return (per_elem * self.sample_weights(target).reshape(per_elem.shape)).mean()

    def extra_repr(self) -> str:
        return (f"bins={self.weights.numel()} x {self.width:g}y from {self.low:g}, "
                f"weight range [{self.weights.min():.2f}, {self.weights.max():.2f}]")


def regression_output(criterion: nn.Module, output: torch.Tensor) -> torch.Tensor:
    """The scalar prediction the metrics score: the head output itself, the
    soft-label criterion's expectation when the head is a bin distribution, or
    the age column of a multi-task head."""
    predict = getattr(criterion, "predict", None)
    return predict(output) if callable(predict) else output


def regression_target(criterion: nn.Module, target: torch.Tensor) -> torch.Tensor:
    """The scalar target the metrics score: the target itself, or the age column
    of a multi-task ``[age, abnormal]`` target."""
    pick = getattr(criterion, "metric_target", None)
    return pick(target) if callable(pick) else target


class AgeGapCovariancePenalty:
    """Penalty on the covariance between the target and the prediction error (the age gap).

    A model trained on a squared or Huber error predicts the conditional mean of the target, so its
    error ``e = prediction - target`` falls with the target: old recordings are predicted too young
    and young ones too old. The penalty is ``weight * c^2`` with ``c = Cov(target, e)``; with a
    z-scored target of unit variance ``c`` is the slope of the error on the target.

    One training step's batch is too small to estimate ``c``: its sampling noise is of the size of
    ``c`` itself, and the square of a batch covariance would mostly penalise the error variance of
    the batch. ``c`` is therefore a running mean over steps (``momentum``, bias-corrected), and each
    step contributes the gradient of ``c^2`` at that running value::

        penalty = weight * (c_run^2 + 2 * c_run * (c_batch - stopgrad(c_batch)))

    Its value is ``weight * c_run^2`` and its gradient ``2 * weight * c_run * d c_batch``. With
    ``weight = 0`` the running covariance is still tracked (a monitor), and the penalty is zero.
    One running value per process (each DDP rank keeps its own).
    """

    def __init__(self, weight: float = 0.0, momentum: float = 0.99):
        if weight < 0 or not 0 <= momentum < 1:
            raise ValueError("age-gap penalty: weight >= 0 and 0 <= momentum < 1 are required")
        self.weight, self.momentum = float(weight), float(momentum)
        self.mean, self.steps = 0.0, 0

    @property
    def covariance(self) -> float:
        """The bias-corrected running covariance (0 before the first step)."""
        return self.mean / (1 - self.momentum ** self.steps) if self.steps else 0.0

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor,
                 penalise: bool = True) -> Tuple[torch.Tensor, float]:
        """(penalty, running covariance) of one step. ``prediction`` / ``target``: ``[B]`` in the
        units of the loss. ``penalise=False`` (or one sample): the step is not counted and the
        penalty is zero."""
        prediction, target = prediction.float().reshape(-1), target.detach().float().reshape(-1)
        zero = prediction.new_zeros(())
        if not penalise or prediction.numel() < 2:
            return zero, self.covariance
        error = prediction - target
        batch = ((target - target.mean()) * (error - error.mean())).mean()
        self.mean = self.momentum * self.mean + (1 - self.momentum) * float(batch.detach())
        self.steps += 1
        running = self.covariance
        if self.weight <= 0:
            return zero, running
        return self.weight * (running ** 2 + 2 * running * (batch - batch.detach())), running


def model_condition(criterion: nn.Module, target: torch.Tensor):
    """The extra model input a criterion takes from the target (the known
    normal/abnormal label for a label-conditioned age head), else ``None``."""
    pick = getattr(criterion, "condition", None)
    return pick(target) if callable(pick) else None


class AbnormalConditionedAgeCriterion(nn.Module):
    """Age loss for a head conditioned on the known normal/abnormal label.

    The loader yields ``[age_z, abnormal]``; ``condition`` hands the label
    column to the model (``model(x, condition=...)``) and the age criterion
    scores only the age column (``metric_target``), so every age metric is
    unchanged and nothing is predicted for the label.
    """

    def __init__(self, age_criterion: nn.Module):
        super().__init__()
        self.age_criterion = age_criterion

    def condition(self, target: torch.Tensor) -> torch.Tensor:
        return target[..., -1]

    def metric_target(self, target: torch.Tensor) -> torch.Tensor:
        return target[..., :1]

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.age_criterion(output, target[..., :1])


class SessionFeatureAgeCriterion(nn.Module):
    """Age loss for a model that also takes session-level features.

    The loader yields ``[age_z, *features]``; ``condition`` hands the feature
    columns to the model (``model(x, condition=...)``) and the age criterion
    scores only the age column, so every age metric is unchanged.
    """

    def __init__(self, age_criterion: nn.Module):
        super().__init__()
        self.age_criterion = age_criterion

    def condition(self, target: torch.Tensor) -> torch.Tensor:
        return target[..., 1:]

    def metric_target(self, target: torch.Tensor) -> torch.Tensor:
        return target[..., :1]

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.age_criterion(output, target[..., :1])


def masked_bce_with_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean BCE-with-logits over the entries whose target is finite (NaN =
    unknown label, also after mixup blends it with a known one); 0 when none is."""
    known = torch.isfinite(target)
    if not bool(known.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[known].float(), target[known].float())


def present_class_bce_with_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Class-balanced multi-label BCE: per class (last dim) the mean BCE over its
    known (finite) labels, kept only for the classes with a positive label
    (> 0, also a mixup blend) in the batch, then the mean over those classes;
    0 when no class has a positive."""
    known = torch.isfinite(target)
    present = (known & (torch.nan_to_num(target, nan=0.0) > 0)).any(dim=0)
    if not bool(present.any()):
        return logits.sum() * 0.0
    per_class = []
    for k in torch.nonzero(present).flatten().tolist():
        m = known[:, k]
        per_class.append(F.binary_cross_entropy_with_logits(logits[m, k].float(), target[m, k].float()))
    return torch.stack(per_class).mean()


class MultiTaskAgeCriterion(nn.Module):
    """Brain age + normal/abnormal: ``age_criterion`` on the age column plus
    ``abnormal_weight`` x BCE-with-logits on the abnormal logit.

    With multi-task targets (``data.multitask_targets``) the head emits
    ``[age, status_logit, *pathology_logits]`` and the loader
    ``[age_z, status, *pathology]`` with NaN for unknown labels; the loss adds
    ``pathology_weight`` x the mean BCE over the known pathology entries, and
    both BCE terms skip unknown labels (:func:`masked_bce_with_logits`).

    The head emits ``[age, abnormal_logit]`` and the loader ``[age_z, abnormal]``
    (``abnormal`` in {0, 1}, or a mixup blend of the two). Returns a
    :class:`LossBreakdown` (``regression`` and ``abnormal`` components, unweighted)
    so both terms are logged. ``predict`` / ``metric_target`` hand every age
    metric just the age column, so MAE, model selection and the cohort metrics
    are unchanged.
    """

    def __init__(self, age_criterion: nn.Module, abnormal_weight: float = 0.5,
                 pathology_weight: float = 0.5, class_names: Optional[Sequence[str]] = None,
                 pathology_reduction: str = "known", age_weight: float = 1.0,
                 age_input: bool = False, status_input: bool = False):
        super().__init__()
        if pathology_reduction not in ("known", "present"):
            raise ValueError(f"loss.pathology_reduction must be known or present, got {pathology_reduction!r}")
        self.pathology_reduction = pathology_reduction
        self.age_criterion = age_criterion
        self.abnormal_weight = float(abnormal_weight)
        self.pathology_weight = float(pathology_weight)
        self.class_names = list(class_names or [])
        # age_weight = 0: classification only. age_input: the model takes the
        # (z-scored) age target column as its condition (model.age_input).
        self.age_weight = float(age_weight)
        self.age_input = bool(age_input)
        # status_input: a cascade head (model.multitask_head.cascade) takes the
        # known class labels (the target's class columns) as its condition.
        self.status_input = bool(status_input)
        if self.age_input and self.status_input:
            raise ValueError("age_input and status_input cannot be combined")
        if self.age_input:
            self.condition = self._age_condition
        elif self.status_input:
            self.condition = self._status_condition

    @staticmethod
    def _status_condition(target: torch.Tensor) -> torch.Tensor:
        return target[..., 1:]

    @staticmethod
    def _age_condition(target: torch.Tensor) -> torch.Tensor:
        return target[..., :1]

    def predict(self, output: torch.Tensor) -> torch.Tensor:
        return output[..., :1]

    def metric_target(self, target: torch.Tensor) -> torch.Tensor:
        return target[..., :1]

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> LossBreakdown:
        age = self.age_criterion(output[..., :1], target[..., :1])
        if output.shape[-1] <= 2:
            abnormal = F.binary_cross_entropy_with_logits(
                output[..., -1].float(), target[..., -1].float())
            return LossBreakdown(total=self.age_weight * age + self.abnormal_weight * abnormal,
                                 components={"regression": age, "abnormal": abnormal})
        abnormal = masked_bce_with_logits(output[..., 1], target[..., 1])
        logits, labels = output[..., 2:].reshape(-1, output.shape[-1] - 2), target[..., 2:].reshape(-1, target.shape[-1] - 2)
        pathology = (present_class_bce_with_logits(logits, labels) if self.pathology_reduction == "present"
                     else masked_bce_with_logits(logits, labels))
        return LossBreakdown(total=self.age_weight * age + self.abnormal_weight * abnormal
                             + self.pathology_weight * pathology,
                             components={"regression": age, "abnormal": abnormal,
                                         "pathology": pathology})


def build_regression_criterion(cfg: Optional[LossConfig] = None,
                               target_stats: Optional[Tuple[float, float]] = None,
                               train_targets=None) -> nn.Module:
    """Select the downstream regression criterion.

      * ``"mse"``        -> ``nn.MSELoss``
      * ``"l1"``         -> ``nn.L1Loss``
      * ``"huber"``      -> ``nn.HuberLoss`` (default; robust to the long tails of a
        clinical age distribution)
      * ``"soft_label"`` -> :class:`SoftLabelRegressionLoss`; ``target_stats``
        (the loader's z-scoring mean/std) place its year-valued bins in the
        normalized target space.

    With ``cfg.balance`` set and ``train_targets`` (raw train-window ages)
    given, an mse/l1/huber loss is wrapped in :class:`BalancedRegressionLoss`.
    Without ``train_targets`` (the evaluation path) the loss stays unweighted.
    """
    cfg = cfg or LossConfig()
    name = (cfg.regression_loss or "huber").lower()
    balance = (cfg.balance or "none").lower()
    if balance != "none" and train_targets is not None:
        if name == "soft_label":
            raise ValueError("loss.balance is not supported with regression_loss=soft_label")
        base = {"mse": lambda: nn.MSELoss(reduction="none"),
                "l1": lambda: nn.L1Loss(reduction="none"),
                "huber": lambda: nn.HuberLoss(reduction="none", delta=cfg.huber_delta)}
        if name not in base:
            raise ValueError(
                f"Unknown regression_loss {cfg.regression_loss!r} (expected one of {REGRESSION_LOSSES})")
        low, width, weights = age_balance_weights(train_targets, cfg)
        return BalancedRegressionLoss(base[name](), low, width, weights, target_stats)
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    if name == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    if name == "soft_label":
        centers, sigma = soft_label_centers(cfg), cfg.soft_label_sigma
        if target_stats is not None:
            mean, std = target_stats
            centers, sigma = (centers - mean) / std, sigma / std
        return SoftLabelRegressionLoss(centers, sigma)
    raise ValueError(
        f"Unknown regression_loss {cfg.regression_loss!r} (expected one of {REGRESSION_LOSSES})")


def build_downstream_criterion(
    task: str,
    nb_classes: int,
    cfg: Optional[LossConfig] = None,
    target_stats: Optional[Tuple[float, float]] = None,
    train_targets=None,
) -> nn.Module:
    """Criterion for the downstream head, dispatched on the task.

    Single entry point for both the training and evaluation paths: ``evaluate``
    rebuilds its own criterion, and routing both through here is what stops a
    regression run from silently scoring ages with binary cross-entropy.
    """
    if task == "regression":
        return build_regression_criterion(cfg, target_stats, train_targets)
    return build_classification_criterion(nb_classes, cfg)

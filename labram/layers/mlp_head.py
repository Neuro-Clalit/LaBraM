# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# MLP prediction head on the pooled encoder feature.
# ---------------------------------------------------------

import contextlib
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn


# The gate class of the healthy-anchored head (``model.multitask_head.anchor``):
# 1 = outside the healthy reference, 0 = inside, NaN = unknown.
ANCHOR_CLASS = "reference/outside"


def _mlp(in_features: int, dims: Sequence[int], drop: float):
    layers, width = [], in_features
    for hidden in dims:
        layers += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(drop)]
        width = hidden
    return nn.Sequential(*layers), width


class MLPHead(nn.Module):
    """``[Linear -> GELU -> Dropout] x len(hidden_dims) -> Linear``.

    Applied to the pooled feature (``fc_norm`` of the mean patch token, or
    ``[mean, cls]`` with ``concat_cls_token``), so it replaces only the single
    ``nn.Linear`` head. ``fc`` is the output layer that ``init_scale`` shrinks.
    """

    def __init__(self, in_features: int, num_outputs: int,
                 hidden_dims: Sequence[int] = (256,), drop: float = 0.0):
        super().__init__()
        self.hidden, width = _mlp(in_features, hidden_dims, drop)
        self.fc = nn.Linear(width, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.hidden(x))


class MultiTaskHead(nn.Module):
    """Age regression + normal/abnormal classification from one pooled feature.

    ``shared`` (``[Linear -> GELU -> Dropout] x len(shared_dims)``) feeds two
    dedicated branches of the same form: ``age`` -> ``age_fc`` (the age
    output(s)) and ``abnormal`` -> ``abnormal_fc`` (one logit, abnormal = 1).
    The output is ``[age, abnormal_logit]`` concatenated on the last dim, so
    ``[..., :num_outputs]`` is the age prediction and ``[..., -1]`` the logit;
    with ``class_outputs > 1`` the classification branch emits that many logits
    (``[age, status_logit, *pathology_logits]``).
    ``age_fc`` and ``abnormal_fc`` are the layers ``init_scale`` shrinks.
    """

    def __init__(self, in_features: int, num_outputs: int,
                 shared_dims: Sequence[int] = (256,), age_dims: Sequence[int] = (128,),
                 abnormal_dims: Sequence[int] = (64,), drop: float = 0.0, class_outputs: int = 1):
        super().__init__()
        self.shared, width = _mlp(in_features, shared_dims, drop)
        self.age, age_width = _mlp(width, age_dims, drop)
        self.abnormal, abnormal_width = _mlp(width, abnormal_dims, drop)
        self.age_fc = nn.Linear(age_width, num_outputs)
        # One logit per class output: normal/abnormal, then (multi-task targets)
        # one per diagnosis group.
        self.abnormal_fc = nn.Linear(abnormal_width, class_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x)
        return torch.cat((self.age_fc(self.age(h)), self.abnormal_fc(self.abnormal(h))), dim=-1)


class CascadeMultiTaskHead(MultiTaskHead):
    """Two heads in a cascade: the status / pathology head feeds the age head
    (``model.multitask_head.cascade``).

    With ``h = shared(x)`` (the pooled feature itself for ``shared_dims=[]``)::

        logits = abnormal_fc(abnormal(h))                     # status (+ pathology groups), C logits
        s      = sigmoid(logits)                              # the status input of the age head
        age    = age_fc(h) + status_fc(age([h, status_embed(s)]))

    ``age_fc(h)`` is the plain linear age head; the second term is what the
    status adds. ``status_fc`` starts at zero, so at the start of training the
    age output is that of a linear head on ``h``. With ``age_dims=[]`` the
    status term is linear in ``s`` (one fixed shift in age per class); with
    hidden layers it depends on the recording through ``h``.

    The output is ``[age, logits]`` like :class:`MultiTaskHead`, so criterion,
    metrics and evaluation scripts are shared.

    ``detach_status``: no gradient from the age loss into ``s``, so the status
    head is trained by its classification loss alone and ``s`` stays a
    probability. ``teacher_forcing``: in training mode, the share of samples
    whose ``s`` is replaced by the known label passed as ``status`` (NaN entries
    keep the predicted probability; a mixup blend of labels is used as it is).
    In evaluation mode ``s`` is the predicted probability unless an
    intervention is set.

    :meth:`intervene` replaces ``s`` for every forward inside the ``with``
    block (simulation: what would the age head predict if the status were
    ``value``): ``"label"`` = the known labels passed as ``status`` (predicted
    where unknown), a float or a ``[C]`` tensor = that value for every sample.
    NaN entries of a tensor keep the predicted probability of that class.

    ``anchor_index`` (``model.multitask_head.anchor``, healthy-anchored brain
    age): class ``anchor_index`` of the status head is the gate ``g`` = "outside
    the healthy reference" (1 = abnormal report or a diagnosis, 0 = normal report
    and no diagnosis), and the two terms of the age output get separate roles::

        b   = age_fc(h)                                   # brain age on the healthy scale
        d   = status_fc(age([h, status_embed(s)]))        # correction to the calendar age
        age = b + g * d

    The age loss reaches ``b`` (and, through it, ``h``) with weight ``1 - g``
    only, so recordings outside the reference cannot pull ``b`` towards their
    calendar age; they train ``d`` on top of the value of ``b``. ``g`` carries no
    gradient. In training mode ``g`` is the known label of the gate class (a
    mixup blend as it is) and, where it is unknown, 1 with the predicted
    probability of the class (a Bernoulli draw, so the loss is in expectation
    ``(1 - p) |b - y| + p |sg(b) + d - y|``). In evaluation mode ``g`` is the
    predicted probability, or the gate entry of an intervention:
    ``intervene(0.0)`` ("normal, no diagnosis") returns ``b``. The gate entry of
    ``s`` is not an input of ``d``.
    """

    def __init__(self, in_features: int, num_outputs: int,
                 shared_dims: Sequence[int] = (), age_dims: Sequence[int] = (64,),
                 abnormal_dims: Sequence[int] = (64,), drop: float = 0.0, class_outputs: int = 1,
                 status_embed_dim: int = 16, detach_status: bool = True,
                 teacher_forcing: float = 0.0, anchor_index: Optional[int] = None):
        super().__init__(in_features, num_outputs, shared_dims=shared_dims, age_dims=(),
                         abnormal_dims=abnormal_dims, drop=drop, class_outputs=class_outputs)
        self.in_features, self.num_outputs = int(in_features), int(num_outputs)
        if anchor_index is not None and not 0 <= int(anchor_index) < class_outputs:
            raise ValueError(f"anchor_index {anchor_index} is not one of the {class_outputs} class outputs")
        self.anchor_index = None if anchor_index is None else int(anchor_index)
        self._options = dict(shared_dims=list(shared_dims), age_dims=list(age_dims),
                             abnormal_dims=list(abnormal_dims), drop=drop, class_outputs=class_outputs,
                             status_embed_dim=status_embed_dim, detach_status=detach_status,
                             teacher_forcing=teacher_forcing, anchor_index=self.anchor_index)
        width = self.age_fc.in_features                       # the shared trunk's output width
        self.status_embed = nn.Linear(class_outputs, status_embed_dim)
        self.age, age_width = _mlp(width + status_embed_dim, age_dims, drop)
        self.status_fc = nn.Linear(age_width, num_outputs)
        nn.init.zeros_(self.status_fc.weight)
        nn.init.zeros_(self.status_fc.bias)
        self.detach_status = bool(detach_status)
        self.teacher_forcing = float(teacher_forcing)
        self._intervention: Union[None, str, torch.Tensor] = None

    @contextlib.contextmanager
    def intervene(self, value: Union[str, float, Sequence[float], torch.Tensor]):
        """Set the status input of the age head inside the block (see the class
        docstring). Not for training."""
        if isinstance(value, str):
            if value != "label":
                raise ValueError(f"intervene: expected 'label', a number or a tensor, got {value!r}")
        else:
            value = torch.as_tensor(value, dtype=torch.float32).flatten()
            n = self.abnormal_fc.out_features
            if value.numel() == 1:
                value = value.expand(n)
            if value.numel() != n:
                raise ValueError(f"intervene: {value.numel()} values for {n} status outputs")
        previous, self._intervention = self._intervention, value
        try:
            yield self
        finally:
            self._intervention = previous

    def widened(self, extra: int, std: Optional[float] = None) -> "CascadeMultiTaskHead":
        """A copy of this head for a feature with ``extra`` more values appended
        (``mil.window_features``: [class token, handcrafted features]). Every
        weight keeps its value; the new input columns of the layers that read
        the feature are drawn at the standard deviation of that layer's existing
        weights (``std`` overrides it), as the linear head's are."""
        new = type(self)(self.in_features + extra, self.num_outputs, **self._options)
        old_state, n = self.state_dict(), self.in_features
        with torch.no_grad():
            for name, w in new.state_dict().items():
                o = old_state[name]
                if o.shape == w.shape:
                    w.copy_(o)
                    continue
                if o.dim() != 2 or w.shape[1] != o.shape[1] + extra:
                    raise RuntimeError(f"cannot widen {name}: {tuple(o.shape)} -> {tuple(w.shape)}")
                w[:, :n] = o[:, :n]
                w[:, n:n + extra].normal_(std=float(o.std()) if std is None else std)
                w[:, n + extra:] = o[:, n:]              # e.g. the status embedding after the feature
        return new

    def status_input(self, prob: torch.Tensor, status: Optional[torch.Tensor]) -> torch.Tensor:
        """The status vector the age head reads: the predicted probability
        ``prob`` ``[..., C]``, the known labels ``status`` or the intervention."""
        s = prob.detach() if self.detach_status else prob
        value = self._intervention
        if value is None and not (self.training and self.teacher_forcing > 0):
            return s
        if isinstance(value, torch.Tensor):
            value = value.to(device=s.device, dtype=s.dtype).expand_as(s)
            return torch.where(torch.isfinite(value), value, s)
        if status is None:
            if value == "label":
                raise ValueError("intervene('label') needs the known labels: call the model "
                                 "with condition=<status columns of the target>")
            return s                                           # no labels passed: nothing to force
        label = status.reshape(s.shape).to(s.dtype)
        use = torch.isfinite(label)
        if value is None:                                      # teacher forcing: a share of the samples
            draw = torch.rand(s.shape[:-1], device=s.device) < self.teacher_forcing
            use = use & draw.unsqueeze(-1)
        return torch.where(use, torch.nan_to_num(label), s)

    def gate(self, prob: torch.Tensor, s: torch.Tensor, status: Optional[torch.Tensor]) -> torch.Tensor:
        """The anchor gate ``g`` ``[..., 1]`` in [0, 1], without gradient (see the
        class docstring): ``prob`` = the predicted probabilities, ``s`` = the
        status vector of :meth:`status_input`, ``status`` = the known labels."""
        k = self.anchor_index
        if not self.training or self._intervention is not None:
            return s[..., k:k + 1].detach()                    # predicted, or as the intervention sets it
        g = torch.bernoulli(prob[..., k:k + 1].detach().float())
        if status is not None:
            label = status.reshape(prob.shape)[..., k:k + 1].float()
            g = torch.where(torch.isfinite(label), torch.nan_to_num(label).clamp(0, 1), g)
        return g

    def forward(self, x: torch.Tensor, status: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.shared(x)
        logits = self.abnormal_fc(self.abnormal(h))
        prob = torch.sigmoid(logits)
        s = self.status_input(prob, status)
        b = self.age_fc(h)
        if self.anchor_index is None:
            e = self.status_embed(s.to(h.dtype))
            age = b + self.status_fc(self.age(torch.cat((h, e), dim=-1)))
            return torch.cat((age, logits), dim=-1)
        g = self.gate(prob, s, status).to(b.dtype)
        keep = torch.ones(s.shape[-1], device=s.device, dtype=s.dtype)
        keep[self.anchor_index] = 0                            # the gate is not an input of the correction
        e = self.status_embed((s * keep).to(h.dtype))
        d = self.status_fc(self.age(torch.cat((h, e), dim=-1)))
        b = b.detach() + (1 - g) * (b - b.detach())            # value b, gradient scaled by 1 - g
        return torch.cat((b + g * d, logits), dim=-1)


def build_multitask_head(in_features: int, num_outputs: int, cfg) -> MultiTaskHead:
    """The ``head_type="multitask"`` head of a ``MultiTaskHeadConfig`` (or its
    dict): :class:`CascadeMultiTaskHead` with ``cascade``, else
    :class:`MultiTaskHead`."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    kw = dict(shared_dims=get("shared_dims", [256]), age_dims=get("age_dims", [128]),
              abnormal_dims=get("abnormal_dims", [64]), drop=get("drop", 0.0),
              class_outputs=max(1, len(get("class_names", None) or [])))
    if get("cascade", False):
        anchor_index = None
        if get("anchor", False):
            names, gate = list(get("class_names", None) or []), get("anchor_class", ANCHOR_CLASS)
            if gate not in names:
                raise ValueError(f"model.multitask_head.anchor needs the class {gate!r} among the targets "
                                 f"(data.multitask_targets; dataset_maker/make_multitask_targets.py "
                                 f"--reference-class), got {names}")
            anchor_index = names.index(gate)
        return CascadeMultiTaskHead(in_features, num_outputs, status_embed_dim=get("status_embed_dim", 16),
                                    detach_status=get("detach_status", True),
                                    teacher_forcing=get("teacher_forcing", 0.0),
                                    anchor_index=anchor_index, **kw)
    if get("anchor", False):
        raise ValueError("model.multitask_head.anchor needs model.multitask_head.cascade=true")
    return MultiTaskHead(in_features, num_outputs, **kw)

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from labram.configs.base_configs import ConfigBase
from labram.configs import defaults as conf_consts
from labram.configs.labram_plus_config import LaBraMPlusConfig



@dataclass
class TokenizerConfig(ConfigBase):
    tokenizer_model: str = conf_consts.DEFAULT_TOKENIZER_MODEL
    tokenizer_weight: str = conf_consts.DEFAULT_TOKENIZER_WEIGHT
    codebook_size: int = conf_consts.DEFAULT_CODEBOOK_SIZE
    quantizer_dim: int = conf_consts.DEFAULT_QUANTIZER_DIM


@dataclass
class PretrainModelConfig(ConfigBase):
    model: str = conf_consts.DEFAULT_PRETRAIN_MODEL
    input_size: int = conf_consts.DEFAULT_PRETRAIN_INPUT_SIZE
    rel_pos_bias: bool = conf_consts.DEFAULT_PRETRAIN_REL_POS_BIAS
    abs_pos_emb: bool = conf_consts.DEFAULT_PRETRAIN_ABS_POS_EMB
    layer_scale_init_value: float = conf_consts.DEFAULT_LAYER_SCALE_INIT_VALUE
    drop_path: float = conf_consts.DEFAULT_DROP_PATH
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)


@dataclass
class VQNSPModelConfig(ConfigBase):
    model: str = conf_consts.DEFAULT_VQNSP_MODEL
    input_size: int = conf_consts.DEFAULT_VQNSP_INPUT_SIZE
    ema_decay: float = conf_consts.DEFAULT_VQNSP_EMA_DECAY
    quantize_kmeans_init: bool = conf_consts.DEFAULT_VQNSP_QUANTIZE_KMEANS_INIT
    codebook_size: int = conf_consts.DEFAULT_CODEBOOK_SIZE
    quantizer_dim: int = conf_consts.DEFAULT_QUANTIZER_DIM


@dataclass
class ComponentTrainConfig(ConfigBase):
    """Per-component trainability + learning-rate scaling for the
    codebook-regularized classifier.

    ``lr_scale`` multiplies the base (head) learning rate; for the encoder,
    decoder, and codebook it must be < 1.0 so they update more slowly than the
    classification head. ``n_last_trainable_layers`` (encoder only) freezes all
    but the last N transformer blocks when set; ``None`` trains every layer.
    """
    trainable: bool = True
    lr_scale: float = 1.0
    n_last_trainable_layers: Optional[int] = None


@dataclass
class CodebookRegConfig(ConfigBase):
    """Opt-in codebook regularization for fine-tuning.

    When ``enabled``, the classifier additionally runs the EEG through the
    VQNSP quantizer + decoder and adds spectral (amplitude/phase) and
    quantization losses to the classification loss. Encoder + decoder are
    trainable from pre-trained weights; the codebook is frozen by default.
    """
    enabled: bool = False
    tokenizer_model: str = conf_consts.DEFAULT_TOKENIZER_MODEL
    tokenizer_weight: str = conf_consts.DEFAULT_TOKENIZER_WEIGHT

    # Classification feature sources (concatenated). Supported keys:
    #   'encoder_mean'  encoder patch tokens, mean over chunks (default)
    #   'quantize_mean' quantized codes, mean over chunks
    #   'bag_of_codes'  normalized bag-of-codes statistics
    feature_sources: List[str] = field(default_factory=lambda: ['encoder_mean'])
    features_emb_dim: int = conf_consts.DEFAULT_FEATURES_EMB_DIM
    linear_embedding: bool = True
    norm_embedding: bool = True
    classifier_type: str = 'linear'  # 'linear' | 'mlp'

    encoder: ComponentTrainConfig = field(
        default_factory=lambda: ComponentTrainConfig(trainable=True, lr_scale=0.1, n_last_trainable_layers=2))
    decoder: ComponentTrainConfig = field(
        default_factory=lambda: ComponentTrainConfig(trainable=False, lr_scale=0.1))
    codebook: ComponentTrainConfig = field(
        default_factory=lambda: ComponentTrainConfig(trainable=False, lr_scale=0.1))

    # Loss weights (mapped into a LossConfig at assembly time). Auxiliary terms
    # default small so the classification objective dominates.
    classifier_weight: float = 1.0
    amplitude_weight: float = 1.0
    phase_weight: float = 0.1
    embedding_weight: float = 1.0


@dataclass
class EncoderConfig(ConfigBase):
    """Options of a foreign pretrained encoder, used when ``model.model`` names
    one (``cbramod_*`` / ``reve_*``, ``labram/models/fm_regressor.py``); the
    LaBraM models ignore them.

    ``readout``: how the encoder's channel x patch tokens become the feature
    the head reads. ``mean`` (the default, ``""``) averages all tokens;
    ``attn`` uses the encoder's own pretrained pooling (REVE's query
    attention). A LayerNorm follows either.

    ``input_norm``: amplitude normalisation applied in the model after the
    clip and CAR. ``none`` feeds µV / 100 (CBraMod's unit, and the one REVE's
    authors fine-tune on); ``zscore_window`` z-scores every channel over the
    window and clips at ``+-clip_sd`` (REVE's pretraining normalisation,
    computed per window instead of per session).

    ``drop_path``: stochastic depth of the encoder's layers during training
    (REVE only; its released encoder has none, LaBraM's blocks use
    ``model.drop_path``). The rate rises linearly from 0 at the first layer to
    this value at the last. 0 = off.

    The options below reproduce parts of the encoders' own fine-tuning recipes
    (docs/fm_encoder_onboarding.md, Section 7.4); all default to off.

    ``readout=flatten`` (CBraMod): every channel x patch token of the fixed
    19-slot layout is flattened and projected by one linear layer + ELU to the
    window feature, as the authors' heads do, instead of averaging the tokens.
    ``readout_dropout``: dropout on the window feature (any readout).

    ``lr_scale``: learning-rate multiplier of every encoder layer relative to
    ``optimizer.lr``, which the readout, head and pool keep (the authors train
    the head above the encoder's rate). Combines with ``optimizer.layer_decay``.

    ``probe_epochs``: for the first N epochs the encoder stays frozen and only
    the readout, head (and REVE's pooling query) train, REVE's linear-probe
    stage before fine-tuning.

    ``position_noise`` (REVE): standard deviation of the Gaussian noise added
    to the electrode coordinates during training, in the position table's unit
    (metres; the authors use 0.0025).
    """
    readout: str = ""
    input_norm: str = "none"
    clip_sd: float = 15.0
    drop_path: float = 0.0
    readout_dropout: float = 0.0
    lr_scale: float = 1.0
    probe_epochs: int = 0
    position_noise: float = 0.0


@dataclass
class LoRAConfig(ConfigBase):
    """Low-rank adaptation of the fine-tune encoder (opt-in).

    The pretrained weights are frozen and every target ``nn.Linear`` in every
    transformer block gets a trainable rank-``rank`` update ``B A`` scaled by
    ``alpha / rank`` (``B`` starts at zero, so the model is unchanged at init).
    Adaptation happens at every depth but in a low-dimensional subspace that
    cannot encode thousands of recording identities. ``train_prefixes`` are the
    non-LoRA parameters that stay trainable (the new head and its norms).
    Incompatible with ``trainable_prefixes`` and ``codebook_reg``.
    """
    enabled: bool = False
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    targets: List[str] = field(default_factory=lambda: ["qkv", "proj", "fc1", "fc2"])
    train_prefixes: List[str] = field(default_factory=lambda: ["head", "fc_norm", "cls_norm"])


@dataclass
class AttentionHeadConfig(ConfigBase):
    """``head_type="attention"``: :class:`labram.layers.CLSAttentionHead`.

    One global multi-head attention layer where the encoder's class token
    queries all ``1 + N`` encoder tokens (cls + every channel x time patch),
    residual onto the class token, then ``LayerNorm -> Linear(mlp_hidden_dim) ->
    GELU -> Dropout(drop) -> Linear(nb_classes)``. ``attn_dim`` is the q/k/v
    width (``None`` = ``embed_dim``); it must be divisible by ``num_heads``.
    """
    num_heads: int = conf_consts.DEFAULT_ATTN_HEAD_NUM_HEADS
    attn_dim: Optional[int] = None
    mlp_hidden_dim: int = conf_consts.DEFAULT_ATTN_HEAD_MLP_HIDDEN_DIM
    drop: float = 0.0
    attn_drop: float = 0.0


@dataclass
class MLPHeadConfig(ConfigBase):
    """``head_type="mlp"``: :class:`labram.layers.MLPHead` on the pooled feature,
    ``[Linear(h) -> GELU -> Dropout(drop)]`` for each ``h`` in ``hidden_dims``,
    then ``Linear(nb_classes)``."""
    hidden_dims: List[int] = field(
        default_factory=lambda: [conf_consts.DEFAULT_MLP_HEAD_HIDDEN_DIM])
    drop: float = 0.0


@dataclass
class MultiTaskHeadConfig(ConfigBase):
    """``head_type="multitask"``: :class:`labram.layers.MultiTaskHead` on the
    pooled feature -- a shared MLP trunk (``shared_dims``) feeding a dedicated
    age-regression branch (``age_dims``) and a dedicated normal/abnormal
    classification branch (``abnormal_dims``). Each entry is one
    ``Linear -> GELU -> Dropout(drop)`` layer. Regression (brain age) only; the
    classification loss weight is ``loss.abnormal_weight``.

    ``class_names``: the classification branch's outputs, one logit each. Empty
    (default) = one normal/abnormal logit. With ``data.multitask_targets`` it is
    set from that file (``status_abnormal`` + one ``pathology/<group>`` per NEDC
    diagnosis group); the pathology logits are weighted by
    ``loss.pathology_weight``.

    ``cascade``: :class:`labram.layers.CascadeMultiTaskHead` instead -- the
    status / pathology head feeds the age head. The sigmoid of the class logits
    -> ``Linear(status_embed_dim)`` is concatenated to the feature, and
    ``age_dims`` are the hidden layers of the status term that is added to a
    linear age head (``[]`` = one fixed shift in age per class).
    ``detach_status``: the age loss sends no gradient into the status
    probabilities. ``teacher_forcing``: share of training samples whose status
    input is the known label instead of the predicted probability (unknown
    labels keep the prediction). At evaluation the status input is always the
    predicted probability, unless ``head.intervene(...)`` sets it
    (``scripts/status_counterfactual.py``).

    ``anchor`` (needs ``cascade``; healthy-anchored brain age,
    ``docs/healthy_anchored_brain_age.md``): the linear age head becomes the
    brain age on the healthy scale and the status term a correction to the
    calendar age, switched by the class ``anchor_class`` of the targets
    (1 = outside the healthy reference: abnormal report or a diagnosis;
    ``multitask_targets_v3.npz``). Recordings outside the reference do not
    train the linear age head; ``head.intervene(0.0)`` returns its output."""
    shared_dims: List[int] = field(default_factory=lambda: [256])
    age_dims: List[int] = field(default_factory=lambda: [128])
    abnormal_dims: List[int] = field(default_factory=lambda: [64])
    drop: float = 0.0
    class_names: List[str] = field(default_factory=list)
    cascade: bool = False
    status_embed_dim: int = 16
    detach_status: bool = True
    teacher_forcing: float = 0.0
    anchor: bool = False
    anchor_class: str = "reference/outside"


@dataclass
class FinetuneModelConfig(ConfigBase):
    model: str = conf_consts.DEFAULT_FINETUNE_MODEL
    input_size: int = conf_consts.DEFAULT_FINETUNE_INPUT_SIZE
    qkv_bias: bool = conf_consts.DEFAULT_FINETUNE_QKV_BIAS
    rel_pos_bias: bool = conf_consts.DEFAULT_FINETUNE_REL_POS_BIAS
    abs_pos_emb: bool = conf_consts.DEFAULT_FINETUNE_ABS_POS_EMB
    layer_scale_init_value: float = conf_consts.DEFAULT_LAYER_SCALE_INIT_VALUE
    drop: float = conf_consts.DEFAULT_DROP
    attn_drop_rate: float = conf_consts.DEFAULT_ATTN_DROP_RATE
    drop_path: float = conf_consts.DEFAULT_DROP_PATH
    use_mean_pooling: bool = conf_consts.DEFAULT_FINETUNE_USE_MEAN_POOLING
    # With mean pooling, also feed the (separately normalized) class token to
    # the head: features = [mean patch token, cls token], width 2 * embed_dim.
    concat_cls_token: bool = conf_consts.DEFAULT_FINETUNE_CONCAT_CLS_TOKEN
    # "linear": the pooled feature above -> Linear. "mlp": the pooled feature
    # -> MLP (mlp_head). "attention": the class token attends over all encoder
    # tokens, then an MLP predicts (attention_head); use_mean_pooling is then
    # unused and the pretrained final norm is kept.
    head_type: str = conf_consts.DEFAULT_FINETUNE_HEAD_TYPE
    attention_head: AttentionHeadConfig = field(default_factory=AttentionHeadConfig)
    mlp_head: MLPHeadConfig = field(default_factory=MLPHeadConfig)
    # "multitask": age + normal/abnormal from one pooled feature (multitask_head).
    multitask_head: MultiTaskHeadConfig = field(default_factory=MultiTaskHeadConfig)
    # head_type=multitask with loss.age_weight=0: the recording's known age as a
    # model input for the status / pathology heads. "tokens": the z-scored age
    # (the loader's age target) -> Linear(1 -> embed_dim) -> LayerNorm is one
    # extra token in the encoder's sequence (the session-token path, one group
    # [1, 1]). Needs the age at inference too.
    age_input: str = "off"
    # Condition the age head on the recording's known normal/abnormal label: a
    # soft one-hot [1 - a, a] -> Linear(2 -> abnormal_embed_dim, no bias) is
    # concatenated to the pooled feature (the label is an input, not predicted).
    # Needs the label at inference too.
    condition_on_abnormal: bool = False
    abnormal_embed_dim: int = 16
    # Session-level classical EEG features (data.session_features):
    # "off"; "tokens" -- each feature group's tokens ([n, dim] per recording,
    # e.g. 19 channel tokens + 6 filter-bank Riemann tokens) are projected to
    # the embedding width and appended to the transformer's token sequence;
    # "only" -- no EEG encoder: the head (head_type linear or mlp) sees just
    # the flattened features; "head" -- the flattened features (e.g. clinical
    # condition vectors, dataset_maker/make_condition_features.py) -> Linear(->
    # session_head_dim, no bias) concatenated to the pooled EEG feature before
    # the head. session_feature_groups ([[n, dim], ...]) is set from the
    # feature file at runtime.
    session_features: str = "off"
    session_feature_groups: List[List[int]] = field(default_factory=list)
    session_feature_drop: float = 0.0
    # "tokens" only: where the feature tokens are layer-normalized. "post":
    # Linear -> LayerNorm, its gain initialized to session_token_gain (0.5 ~ the
    # per-token RMS of the pretrained EEG tokens, 0.57), so both token kinds
    # enter the transformer at the same scale; "pre": LayerNorm over each
    # token's features -> Linear; "both"; "none". (The features themselves are
    # already standardized per column with training-split statistics.)
    session_feature_norm: str = "post"
    session_token_gain: float = 0.5
    session_head_dim: int = 32
    # Number of transformer blocks; None = the registry model's own depth (12
    # for labram_base_*). A pretrained checkpoint then loads into the first
    # ``depth`` blocks and its deeper blocks are ignored.
    depth: Optional[int] = None
    # Clip the raw EEG to +-input_clip_uv microvolts before the model sees it
    # (artifact spikes); 0 = off. Applied inside the model, before CAR, so
    # training and evaluation clip identically.
    input_clip_uv: float = 0.0
    # PyTorch's fused scaled_dot_product_attention in every transformer block
    # (same maths as the explicit softmax(q k^T) v, fewer and faster kernels).
    fused_attention: bool = True
    init_scale: float = conf_consts.DEFAULT_FINETUNE_INIT_SCALE
    nb_classes: int = conf_consts.DEFAULT_FINETUNE_NB_CLASSES
    # "classification" or "regression". Both use nb_classes == 1 for a single
    # output unit -- binary classification and scalar regression are only
    # distinguishable by this field, so it selects the criterion, the metrics and
    # the model-selection direction. Set from the dataset bundle at runtime.
    task: str = conf_consts.DEFAULT_FINETUNE_TASK
    # (mean, std) the dataset used to z-score a regression target, so evaluation
    # can report metrics in the target's original units.
    target_stats: Optional[Tuple[float, float]] = None
    # Parameter-name prefixes left trainable; everything else is frozen after
    # the checkpoint loads. Empty = train everything. ["head"] is a pure
    # regression/classification-head probe; ["head", "fc_norm", "blocks.11"]
    # also adapts the last block.
    trainable_prefixes: List[str] = field(default_factory=list)
    # Options of a foreign pretrained encoder (model.model = cbramod_* / reve_*).
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    codebook_reg: CodebookRegConfig = field(default_factory=CodebookRegConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    @property
    def foreign_encoder(self) -> bool:
        """True when ``model`` names a third-party encoder (CBraMod, REVE)."""
        return str(self.model).startswith(("cbramod_", "reve_"))

    def validate(self) -> None:
        if self.task not in ("classification", "regression"):
            raise ValueError(
                f"model.task must be 'classification' or 'regression', got {self.task!r}")
        if self.encoder.readout not in ("", "mean", "attn", "flatten"):
            raise ValueError("model.encoder.readout must be '', 'mean', 'attn' or 'flatten', "
                             f"got {self.encoder.readout!r}")
        if (not 0.0 <= self.encoder.readout_dropout < 1.0 or self.encoder.lr_scale <= 0
                or self.encoder.probe_epochs < 0 or self.encoder.position_noise < 0):
            raise ValueError("model.encoder needs readout_dropout in [0, 1), lr_scale > 0, "
                             "probe_epochs >= 0 and position_noise >= 0")
        if self.encoder.input_norm not in ("none", "zscore_window"):
            raise ValueError("model.encoder.input_norm must be 'none' or 'zscore_window', "
                             f"got {self.encoder.input_norm!r}")
        if not 0.0 <= self.encoder.drop_path < 1.0:
            raise ValueError(f"model.encoder.drop_path must be in [0, 1), got {self.encoder.drop_path}")
        if self.foreign_encoder:
            # The foreign-encoder model has the plain readout and heads only.
            unsupported = [name for name, on in (
                ("model.codebook_reg", self.codebook_reg.enabled), ("model.lora", self.lora.enabled),
                ("model.session_features", self.session_features != "off"),
                ("model.age_input", self.age_input != "off"),
                ("model.condition_on_abnormal", self.condition_on_abnormal),
                ("model.head_type=attention", self.head_type == "attention"),
                ("model.concat_cls_token", self.concat_cls_token),
                ("model.depth", self.depth is not None)) if on]
            if unsupported:
                raise ValueError(f"model.model={self.model!r} (a foreign encoder) does not support "
                                 + ", ".join(unsupported))
        if self.lora.enabled:
            if self.trainable_prefixes:
                raise ValueError("model.lora cannot be combined with model.trainable_prefixes")
            if self.codebook_reg.enabled:
                raise ValueError("model.lora is not supported with model.codebook_reg")
            if self.lora.rank < 1:
                raise ValueError(f"model.lora.rank must be >= 1, got {self.lora.rank}")
        if self.concat_cls_token and not self.use_mean_pooling:
            raise ValueError("model.concat_cls_token requires model.use_mean_pooling")
        if self.head_type not in ("linear", "mlp", "attention", "multitask"):
            raise ValueError(
                "model.head_type must be 'linear', 'mlp', 'attention' or 'multitask', "
                f"got {self.head_type!r}")
        if self.condition_on_abnormal:
            if self.task != "regression":
                raise ValueError("model.condition_on_abnormal needs the regression (brain-age) task")
            if self.head_type not in ("linear", "mlp"):
                raise ValueError("model.condition_on_abnormal works with head_type linear or mlp "
                                 f"(it feeds the pooled feature), got {self.head_type!r}")
            if self.codebook_reg.enabled or self.lora.enabled:
                raise ValueError("model.condition_on_abnormal is not supported with "
                                 "model.codebook_reg or model.lora")
            if self.abnormal_embed_dim < 1:
                raise ValueError(f"model.abnormal_embed_dim must be >= 1, got {self.abnormal_embed_dim}")
        if self.session_features not in ("off", "tokens", "only", "head"):
            raise ValueError("model.session_features must be 'off', 'tokens', 'only' or 'head', "
                             f"got {self.session_features!r}")
        if self.session_features != "off":
            if self.task != "regression":
                raise ValueError("model.session_features needs the regression (brain-age) task")
            if (self.condition_on_abnormal or self.head_type == "multitask"
                    or self.codebook_reg.enabled or self.lora.enabled):
                raise ValueError("model.session_features is not supported with "
                                 "condition_on_abnormal, head_type=multitask, codebook_reg "
                                 "or lora")
            if self.session_feature_norm not in ("post", "pre", "both", "none"):
                raise ValueError("model.session_feature_norm must be post, pre, both or none, "
                                 f"got {self.session_feature_norm!r}")
            if (self.session_features in ("only", "head")
                    and self.head_type not in ("linear", "mlp")):
                raise ValueError(f"model.session_features={self.session_features} needs head_type "
                                 f"linear or mlp, got {self.head_type!r}")
            if self.session_features == "head" and self.session_head_dim < 1:
                raise ValueError("model.session_head_dim must be >= 1")
        if self.head_type == "multitask":
            if self.task != "regression":
                raise ValueError("model.head_type=multitask needs the regression (brain-age) task")
            if self.codebook_reg.enabled or self.lora.enabled:
                raise ValueError("model.head_type=multitask is not supported with "
                                 "model.codebook_reg or model.lora")
            mh = self.multitask_head
            if mh.cascade and self.age_input != "off":
                raise ValueError("model.multitask_head.cascade is not supported with model.age_input")
            if mh.anchor and not mh.cascade:
                raise ValueError("model.multitask_head.anchor needs model.multitask_head.cascade=true")
            if mh.status_embed_dim < 1 or not 0.0 <= mh.teacher_forcing <= 1.0:
                raise ValueError("model.multitask_head needs status_embed_dim >= 1 and "
                                 "teacher_forcing in [0, 1]")
        if self.age_input not in ("off", "tokens"):
            raise ValueError(f"model.age_input must be 'off' or 'tokens', got {self.age_input!r}")
        if self.age_input != "off" and (self.head_type != "multitask" or self.session_features != "off"):
            raise ValueError("model.age_input needs head_type=multitask and no model.session_features")
        if self.head_type == "mlp" and self.codebook_reg.enabled:
            raise ValueError("model.head_type=mlp is not supported with model.codebook_reg")
        if self.depth is not None:
            if self.depth < 1:
                raise ValueError(f"model.depth must be >= 1, got {self.depth}")
            if self.codebook_reg.enabled:
                raise ValueError("model.depth is not supported with model.codebook_reg")
        if self.input_clip_uv < 0:
            raise ValueError(f"model.input_clip_uv must be >= 0, got {self.input_clip_uv}")
        if self.input_clip_uv > 0 and self.codebook_reg.enabled:
            raise ValueError("model.input_clip_uv is not supported with model.codebook_reg")
        if self.head_type == "attention":
            if self.concat_cls_token:
                raise ValueError("model.concat_cls_token is not used with model.head_type=attention")
            if self.codebook_reg.enabled:
                raise ValueError("model.head_type=attention is not supported with model.codebook_reg")
            attn_dim = self.attention_head.attn_dim
            if attn_dim is not None and attn_dim % self.attention_head.num_heads:
                raise ValueError(
                    f"model.attention_head.attn_dim={attn_dim} is not divisible by "
                    f"num_heads={self.attention_head.num_heads}")

    @property
    def is_regression(self) -> bool:
        return self.task == "regression"


@dataclass
class FinetuneCheckpointConfig(ConfigBase):
    """Checkpoint-loading knobs that only apply during fine-tuning."""
    finetune: str = conf_consts.DEFAULT_FINETUNE_CHECKPOINT
    model_key: str = conf_consts.DEFAULT_FINETUNE_MODEL_KEY
    model_prefix: str = conf_consts.DEFAULT_FINETUNE_MODEL_PREFIX
    model_filter_name: str = conf_consts.DEFAULT_FINETUNE_MODEL_FILTER_NAME


# ============================================================
# Architecture-level configs (transformer backbone hyperparams)
# ============================================================


@dataclass
class TransformerArchConfig(ConfigBase):
    """All serialisable hyperparams of NeuralTransformerBase.

    Non-serialisable params (``norm_layer``, ``qk_norm``) stay as
    keyword arguments on the model constructors; they are set by the
    timm registry factory and are not user-configurable from YAML/JSON.
    """
    eeg_window_size: int = conf_consts.DEFAULT_ARCH_EEG_WINDOW_SIZE
    patch_size: int = conf_consts.DEFAULT_ARCH_PATCH_SIZE
    in_chans: int = conf_consts.DEFAULT_ARCH_IN_CHANS
    out_chans: int = conf_consts.DEFAULT_ARCH_OUT_CHANS
    num_classes: int = conf_consts.DEFAULT_ARCH_NUM_CLASSES
    embed_dim: int = conf_consts.DEFAULT_ARCH_EMBED_DIM
    depth: int = conf_consts.DEFAULT_ARCH_DEPTH
    num_heads: int = conf_consts.DEFAULT_ARCH_NUM_HEADS
    mlp_ratio: float = conf_consts.DEFAULT_ARCH_MLP_RATIO
    qkv_bias: bool = conf_consts.DEFAULT_ARCH_QKV_BIAS
    drop_rate: float = conf_consts.DEFAULT_ARCH_DROP_RATE
    attn_drop_rate: float = conf_consts.DEFAULT_ARCH_ATTN_DROP_RATE
    drop_path_rate: float = conf_consts.DEFAULT_ARCH_DROP_PATH_RATE
    init_values: Optional[float] = None
    use_abs_pos_emb: bool = conf_consts.DEFAULT_ARCH_USE_ABS_POS_EMB
    use_rel_pos_bias: bool = conf_consts.DEFAULT_ARCH_USE_REL_POS_BIAS
    use_shared_rel_pos_bias: bool = conf_consts.DEFAULT_ARCH_USE_SHARED_REL_POS_BIAS
    use_mean_pooling: bool = conf_consts.DEFAULT_ARCH_USE_MEAN_POOLING
    concat_cls_token: bool = conf_consts.DEFAULT_ARCH_CONCAT_CLS_TOKEN
    head_type: str = conf_consts.DEFAULT_ARCH_HEAD_TYPE
    attention_head: AttentionHeadConfig = field(default_factory=AttentionHeadConfig)
    mlp_head: MLPHeadConfig = field(default_factory=MLPHeadConfig)
    multitask_head: MultiTaskHeadConfig = field(default_factory=MultiTaskHeadConfig)
    # Age head conditioned on the known normal/abnormal label (see FinetuneModelConfig).
    condition_on_abnormal: bool = False
    abnormal_embed_dim: int = 16
    # Session-level classical features as extra tokens / the only input (see
    # FinetuneModelConfig).
    session_features: str = "off"
    session_feature_groups: List[List[int]] = field(default_factory=list)
    session_feature_drop: float = 0.0
    session_feature_norm: str = "post"
    session_token_gain: float = 0.5
    session_head_dim: int = 32
    init_scale: float = conf_consts.DEFAULT_ARCH_INIT_SCALE
    init_std: float = conf_consts.DEFAULT_ARCH_INIT_STD
    use_norm: bool = conf_consts.DEFAULT_ARCH_USE_NORM
    max_time_patches: int = conf_consts.DEFAULT_ARCH_MAX_TIME_PATCHES
    # Symmetric clip of the raw input in model-input units (uV / 100); 0 = off.
    input_clip: float = 0.0
    # LaBraM++ input preprocessing (CAR + z-scoring); disabled by default so the
    # backbone reproduces the original LaBraM behaviour.
    labram_plus: LaBraMPlusConfig = field(default_factory=LaBraMPlusConfig)


@dataclass
class NeuralTransformerForMEMConfig(TransformerArchConfig):
    """TransformerArchConfig extended with the masked-EEG head vocab size."""
    vocab_size: int = conf_consts.DEFAULT_ARCH_VOCAB_SIZE


@dataclass
class QuantizerConfig(ConfigBase):
    """Config for NormEMAVectorQuantizer."""
    num_codebook_tokens: int = conf_consts.DEFAULT_CODEBOOK_SIZE
    quantizer_dim: int = conf_consts.DEFAULT_QUANTIZER_DIM
    decay: float = conf_consts.DEFAULT_VQNSP_EMA_DECAY
    kmeans_init: bool = conf_consts.DEFAULT_VQNSP_QUANTIZE_KMEANS_INIT
    beta: float = conf_consts.DEFAULT_QUANTIZER_BETA


@dataclass
class VQNSPArchConfig(ConfigBase):
    """Architecture config for a VQNSP tokenizer (encoder + decoder + quantizer)."""
    encoder: TransformerArchConfig = field(default_factory=TransformerArchConfig)
    decoder: TransformerArchConfig = field(default_factory=TransformerArchConfig)
    quantizer: QuantizerConfig = field(default_factory=QuantizerConfig)
    decoder_out_dim: int = conf_consts.DEFAULT_ARCH_DECODER_OUT_DIM
    smooth_l1_loss: bool = conf_consts.DEFAULT_ARCH_SMOOTH_L1_LOSS
    # LaBraM++ mode for the tokenizer: input preprocessing (CAR + z-scoring) and
    # the sin/cos phase-loss selection flow from here. Disabled by default.
    labram_plus: LaBraMPlusConfig = field(default_factory=LaBraMPlusConfig)





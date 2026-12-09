"""Handcrafted window features (mil.window_features) with a foreign encoder (REVE) and the shared
bag forward (labram/models/bag_forward.py::BagForwardMixin.join_window_features)."""
import glob
import os
import sys

import pytest
import torch

from labram.data.eeg_constants import get_channel_indices
from labram.layers.window_features import N_CHANNELS, WindowFeatureBranch

DROP = ["A1", "A2", "T1", "T2"]
NAMES = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
         "FZ", "CZ", "PZ"]
DIM = 8


def _cfg(tmp_path, model="reve_tiny_patch200", **over):
    from test_fm_finetune import _cfg as base
    return base(tmp_path, model, **{
        "mil.enabled": True, "mil.bag_size": 3, "mil.pool": "gated", "mil.gated": False, "mil.score_input": "h",
        "mil.window_features": "handcrafted", "mil.feature_dim": DIM, "mil.feature_norm": "layernorm",
        "mil.feature_fit_batches": 3, "channel_drop.enabled": True, "channel_drop.prob": 0.0,
        "channel_drop.consistency_weight": 0.0, **over})


def _windows(n, seed=0):
    """``n`` windows ``[n, 19, 10, 200]`` in µV / 100 with correlated channels."""
    g = torch.Generator().manual_seed(seed)
    common = torch.randn(n, 1, 2000, generator=g)
    x = 20.0 * (torch.randn(n, N_CHANNELS, 2000, generator=g) + 0.7 * common)
    return (x / 100).reshape(n, N_CHANNELS, 10, 200)


def _model(tmp_path, **over):
    """A tiny REVE regressor with a fitted feature branch, in eval mode."""
    from labram.runs import run_finetune
    cfg, _ = _cfg(tmp_path, **over)
    cfg.model.nb_classes = 1                     # set from the dataset in a run
    torch.manual_seed(0)
    model = run_finetune.get_model(cfg)
    ci = get_channel_indices(NAMES)
    model.window_feat.set_channels(ci)
    model.window_feat.extract.fit(_windows(48, seed=1).flatten(2) * 100)
    return model.eval(), ci


def test_window_mode_joins_the_features_to_the_encoder_feature(tmp_path):
    model, ci = _model(tmp_path)
    assert model.head.in_features == model.num_features + DIM == model.mil.pool.dim
    x = _windows(5)
    with torch.no_grad():
        out, feature = model(x, ci, return_features=True)
        joined = torch.cat((feature, model.window_feat(x, ci)), -1)
        assert feature.shape == (5, model.num_features)             # the cache feature stays the encoder's
        assert torch.allclose(out, model.head(joined), atol=1e-6)
        assert torch.allclose(model(x, ci), out, atol=1e-6)


def test_features_come_from_the_raw_input_whatever_the_encoder_preprocessing(tmp_path):
    """REVE's own clip / z-score act on the encoder's copy of the window, not on the features."""
    plain, ci = _model(tmp_path / "a")
    other, _ = _model(tmp_path / "b", **{"model.encoder.input_norm": "zscore_window", "model.input_clip_uv": 30.0})
    assert other.input_norm == "zscore_window" and other.input_clip > 0
    other.window_feat.load_state_dict(plain.window_feat.state_dict())
    x = _windows(4, seed=2)
    seen = []
    hook = other.window_feat.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    with torch.no_grad():
        other(x, ci)
        mask = torch.ones(1, 4, dtype=torch.bool)
        other(x, ci, bag={"mask": mask, "q": None, "t": torch.zeros(1, 4)})
        hook.remove()
        assert len(seen) == 2 and all(torch.equal(s, x) for s in seen)
        assert torch.allclose(other.window_feat(x, ci), plain.window_feat(x, ci), atol=1e-6)


def test_bag_mode_reads_the_same_joined_vector(tmp_path):
    """Bag ``h`` = window-mode [encoder feature, features], also with an absent channel and chunked encoding."""
    model, ci = _model(tmp_path)
    x = _windows(6, seed=3)
    x[:3, 4] = 0.0                                                   # three windows lack one channel
    present = x.flatten(2).abs().sum(-1) > 0
    mask = torch.ones(2, 3, dtype=torch.bool)
    bag = {"mask": mask, "q": None, "t": torch.zeros(2, 3), "present": present, "ci_all": ci}
    with torch.no_grad():
        out, alpha, h = model(x, ci, bag=bag)
        assert h.shape == (6, model.num_features + DIM) and out.shape == (2, 1) and alpha.shape == (2, 3)
        feats = model.window_feat(x, ci)
        assert torch.allclose(h[:, model.num_features:], feats, atol=1e-6)
        for rows, chans in ((slice(0, 3), [c for c in range(N_CHANNELS) if c != 4]), (slice(3, 6), list(range(N_CHANNELS)))):
            sub_ci = [ci[0]] + [ci[c + 1] for c in chans]
            _, feature = model(x[rows][:, chans], sub_ci, return_features=True)
            assert torch.allclose(h[rows, :model.num_features], feature, atol=1e-5)
            # window mode on the channel subset places the channels and gives the same features
            assert torch.allclose(model.window_feat(x[rows][:, chans], sub_ci), feats[rows], atol=1e-5)
        chunk = type(model).BAG_ENCODE_CHUNK
        try:
            type(model).BAG_ENCODE_CHUNK = 2
            out2, _, h2 = model(x, ci, bag={**bag, "no_grad_encoder": True})
        finally:
            type(model).BAG_ENCODE_CHUNK = chunk
        assert torch.allclose(h2, h, atol=1e-5) and torch.allclose(out2, out, atol=1e-5)


def test_channel_order_is_taken_from_the_channel_indices(tmp_path):
    """19 channels in another order give the same features (they were used as given before)."""
    model, ci = _model(tmp_path)
    x = _windows(3, seed=4)
    perm = torch.randperm(N_CHANNELS, generator=torch.Generator().manual_seed(0)).tolist()
    ci_perm = [ci[0]] + [ci[p + 1] for p in perm]
    with torch.no_grad():
        ref = model.window_feat(x, ci)
        assert torch.allclose(model.window_feat(x[:, perm], ci_perm), ref, atol=1e-6)
        assert torch.allclose(model.window_feat(x, None), ref, atol=1e-6)        # no indices: as given
    with pytest.raises(ValueError):
        model.window_feat(x, ci[:-1])                                            # 19 channels, 18 indices


def test_unfitted_branch_refuses_to_run():
    branch = WindowFeatureBranch(dim=DIM)
    with pytest.raises(RuntimeError, match="fitted"):
        branch(_windows(2))


def test_projection_trains_in_the_probe_epoch_and_not_in_the_attention_only_epoch(tmp_path):
    model, ci = _model(tmp_path)
    model.train()
    x = _windows(6, seed=5)
    proj = model.window_feat.proj.weight
    # model.encoder.probe_epochs: the encoder is frozen, the readout, head and the feature projection train
    model.set_encoder_trainable(False)
    model(x, ci).sum().backward()
    assert proj.grad is not None and float(proj.grad.abs().sum()) > 0
    frozen = [n for n, p in model.backbone.named_parameters() if p.grad is not None and "cls_query" not in n]
    assert not frozen, frozen[:3]
    model.set_encoder_trainable(True)
    model.zero_grad(set_to_none=True)
    # mil.freeze_encoder_epochs: only the attention pool (and the head, unless frozen) gets a gradient
    mask = torch.ones(2, 3, dtype=torch.bool)
    out, _, _ = model(x, ci, bag={"mask": mask, "q": None, "t": torch.zeros(2, 3), "no_grad_encoder": True})
    out.sum().backward()
    assert proj.grad is None and model.window_feat.out_norm.weight.grad is None
    assert any(p.grad is not None for p in model.mil.parameters())
    model.zero_grad(set_to_none=True)
    out, _, _ = model(x, ci, bag={"mask": mask, "q": None, "t": torch.zeros(2, 3)})    # joint bag epochs
    out.sum().backward()
    assert proj.grad is not None and float(proj.grad.abs().sum()) > 0


def test_feature_parameters_are_in_the_head_learning_rate_group(tmp_path):
    """Full learning rate (not the encoder's ``lr_scale``), and ``mil.head_lr_scale`` in the bag epochs."""
    from labram.optim_factory import LayerDecayValueAssigner, layer_scale_values
    from labram.train.train_mil import split_head_lr
    model, _ = _model(tmp_path)
    n = model.get_num_layers()
    assigner = LayerDecayValueAssigner(layer_scale_values(n, 1.0, 0.2), layer_id_fn=model.layer_id)
    scale = {name: assigner.get_scale(assigner.get_layer_id(name)) for name, _ in model.named_parameters()}
    feature_names = [k for k in scale if k.startswith("window_feat.")]
    assert feature_names and all(scale[k] == 1.0 for k in feature_names)
    assert all(abs(scale[k] - 0.2) < 1e-9 for k in scale if k.startswith("backbone.") and "cls_query" not in k)
    groups = {}
    for name, p in model.named_parameters():
        groups.setdefault(scale[name], []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr_scale": s} for s, ps in groups.items()], lr=1e-3)
    split_head_lr(opt, model, 2.8)
    by_id = {id(p): g for g in opt.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        g = by_id[id(p)]
        if name.startswith(("window_feat.", "head.", "mil.")):
            assert g["mil_lr_factor"] == 2.8 and abs(g["lr_scale"] - 2.8) < 1e-9, name
        else:
            assert "mil_lr_factor" not in g, name


def test_options_that_would_leave_the_features_untrained_or_unfitted_are_rejected(tmp_path):
    from labram.runs.run_finetune import _check_mil_supported
    cfg, _ = _cfg(tmp_path)
    _check_mil_supported(cfg, True)
    cfg.model.trainable_prefixes = ["head.", "mil.", "backbone.net.transformer.layers.1."]
    with pytest.raises(ValueError, match="window_feat"):
        _check_mil_supported(cfg, True)
    cfg.model.trainable_prefixes = ["head.", "mil.", "window_feat."]
    _check_mil_supported(cfg, True)
    cfg.model.trainable_prefixes = []
    cfg.optimizer.model_ema = True
    with pytest.raises(ValueError, match="model_ema"):
        _check_mil_supported(cfg, True)


@pytest.mark.parametrize("recipe", ["p4", "authors"])
def test_reve_with_features_trains_and_is_rescored_from_its_folder(tmp_path, recipe):
    """The RV5F job in small: window phase, attention-only epoch, joint bag epochs; then the saved run
    is rebuilt from its folder and scored."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import eval_age_by_cohort as ev
    from labram.runs import run_finetune
    from test_fm_finetune import AUTHORS
    authors = {"optimizer.layer_decay": 1.0, "model.encoder.lr_scale": 0.2, "model.encoder.probe_epochs": 1,
               **AUTHORS["reve_tiny_patch200"]}
    cfg, out = _cfg(tmp_path, **{
        "trainer.epochs": 3, "mil.window_epochs": 1, "mil.window_minutes_per_epoch": 0.3334,
        "mil.window_bag_repeats": 2, "mil.window_batch_size": 4, "mil.freeze_encoder_epochs": 1,
        "mil.freeze_head": True, "mil.head_lr_scale": 2.8, "mil.window_loss_weight": 0.5, "mil.bag_repeats": 2,
        "mixup.enabled": True, "output.save_ckpt": True, **(authors if recipe == "authors" else {})})
    summary = run_finetune.main(cfg)
    assert summary["best_val_stats"]["mae"] > 0
    run_dir = [d for d in glob.glob(str(out) + "*") if os.path.exists(os.path.join(d, "run_config.yaml"))][0]
    ckpt = "checkpoint-best.pth" if os.path.exists(os.path.join(run_dir, "checkpoint-best.pth")) else "checkpoint.pth"
    state = torch.load(os.path.join(run_dir, ckpt), map_location="cpu", weights_only=False)["model"]
    assert bool(state["window_feat.extract.fitted"]) and int(state["window_feat.channel_index"].min()) > 0
    assert state["head.weight"].shape[1] == state["fc_norm.weight"].shape[0] + DIM
    res = ev.evaluate_run(run_dir, cfg.data.data_path, ckpt, ["test"], torch.device("cpu"),
                          batch_size=4, pred_stats=(50.0, 10.0), stage_dir="none", num_workers=0)
    preds = res["splits"]["test"]["predictions"]
    assert len(preds) == 1 and all(torch.isfinite(torch.tensor(v)) for v in preds.values())
    if recipe == "p4":      # --recenter: the features re-centred on the scored recordings, label-free
        for mode in ev.RECENTER:
            rc = ev.evaluate_run(run_dir, cfg.data.data_path, ckpt, ["test"], torch.device("cpu"), batch_size=4,
                                 pred_stats=(50.0, 10.0), stage_dir="none", num_workers=0, recenter=mode)
            again = rc["splits"]["test"]["predictions"]
            assert rc["recenter"]["mode"] == mode and set(again) == set(preds)
            assert all(torch.isfinite(torch.tensor(v)) for v in again.values())
            assert (rc["recenter"]["reference_windows"]["test"] > 0) == (mode != "recording")


def test_labram_state_dict_keys_with_features_are_unchanged(tmp_path):
    """The P4F checkpoints trained before the shared bag forward must still load strictly."""
    from labram.runs import run_finetune
    cfg, _ = _cfg(tmp_path, model="labram_base_patch200_200", **{"mil.feature_norm": "none"})
    cfg.model.nb_classes = 1
    model = run_finetune.get_model(cfg)
    extra = sorted(k for k in model.state_dict() if k.startswith("window_feat."))
    assert extra == ["window_feat.channel_index", "window_feat.extract.fitted", "window_feat.extract.mean",
                     "window_feat.extract.std", "window_feat.extract.whiten", "window_feat.proj.bias",
                     "window_feat.proj.weight"]
    assert model.head.weight.shape[1] == model.num_features + DIM == model.mil.pool.dim

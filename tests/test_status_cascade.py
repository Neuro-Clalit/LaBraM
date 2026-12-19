"""Cascade multi-task head (model.multitask_head.cascade): the status / pathology
head feeds the age head; teacher forcing, interventions on the status input,
bag training on the P4 schedule and the status simulation script."""
import glob
import os
import pathlib
import sys

import numpy as np
import pytest
import torch
from torch import nn

import labram.models.registry  # noqa: F401
from labram.configs.model_config import FinetuneModelConfig, MultiTaskHeadConfig, TransformerArchConfig
from labram.layers import CascadeMultiTaskHead, MultiTaskHead, build_multitask_head
from labram.losses import MultiTaskAgeCriterion
from labram.losses.regression import model_condition
from labram.models.neural_transformer import NeuralTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
NAN = float("nan")


def _head(classes=3, **kw):
    torch.manual_seed(0)
    head = CascadeMultiTaskHead(32, 1, shared_dims=[], age_dims=[16], abnormal_dims=[8],
                                class_outputs=classes, **kw)
    with torch.no_grad():                     # a status term that is not zero, as after training
        head.status_fc.weight.normal_(std=0.5)
    return head


# ------------------------------------------------------------------ head
def test_builder_picks_the_head_and_the_cascade_starts_as_a_linear_age_head():
    plain = build_multitask_head(32, 1, MultiTaskHeadConfig())
    assert type(plain) is MultiTaskHead
    cfg = MultiTaskHeadConfig(shared_dims=[], age_dims=[16], abnormal_dims=[8], cascade=True,
                              class_names=["status_abnormal", "pathology/a", "pathology/b"])
    head = build_multitask_head(32, 1, cfg)
    assert isinstance(head, CascadeMultiTaskHead) and isinstance(head, MultiTaskHead)
    x = torch.randn(5, 32)
    out = head(x)
    assert out.shape == (5, 4)                                    # [age, status, 2 groups]
    assert torch.allclose(out[:, :1], head.age_fc(x))             # status_fc starts at zero
    assert build_multitask_head(32, 1, cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg)).status_fc


def test_age_loss_reaches_the_status_head_only_without_detach():
    x = torch.randn(4, 32)
    for detach in (True, False):
        head = _head(detach_status=detach)
        head(x)[:, 0].sum().backward()
        grad = head.abnormal_fc.weight.grad
        assert (grad is None or float(grad.abs().sum()) == 0) == detach
        assert float(head.status_embed.weight.grad.abs().sum()) > 0


def test_teacher_forcing_uses_known_labels_in_training_only():
    head = _head(teacher_forcing=1.0)
    prob = torch.full((2, 3), 0.3)
    labels = torch.tensor([[1.0, 0.0, NAN], [NAN, NAN, 1.0]])
    head.train()
    s = head.status_input(prob, labels)
    assert torch.equal(s, torch.tensor([[1.0, 0.0, 0.3], [0.3, 0.3, 1.0]]))    # unknown -> predicted
    assert torch.equal(head.status_input(prob, None), prob)                     # no labels passed
    head.eval()
    assert torch.equal(head.status_input(prob, labels), prob)                   # evaluation: predicted
    half = _head(teacher_forcing=0.5).train()
    torch.manual_seed(1)
    forced = half.status_input(torch.full((4000, 3), 0.3), torch.ones(4000, 3))[:, 0] == 1
    assert 0.45 < float(forced.float().mean()) < 0.55
    assert _head(teacher_forcing=0.0).train().status_input(prob, labels) is not labels


def test_intervene_changes_the_age_and_not_the_logits_and_is_undone():
    head = _head().eval()
    x = torch.randn(6, 32)
    labels = torch.tensor([[1.0, 0.0, NAN]]).expand(6, 3)
    base = head(x)
    with head.intervene(0.0):
        normal = head(x)
    with head.intervene([1.0, NAN, NAN]):
        abnormal = head(x)
    with head.intervene("label"):
        by_label = head(x, status=labels)
        with pytest.raises(ValueError, match="label"):
            head(x)
    assert torch.equal(head(x), base)                                           # restored
    for other in (normal, abnormal, by_label):
        assert torch.equal(other[:, 1:], base[:, 1:])
        assert not torch.allclose(other[:, 0], base[:, 0])
    assert not torch.allclose(normal[:, 0], abnormal[:, 0])
    # the same vector for every sample equals a manual forward with that status
    e = head.status_embed(torch.zeros(6, 3))
    manual = head.age_fc(x) + head.status_fc(head.age(torch.cat((x, e), -1)))
    assert torch.allclose(normal[:, :1], manual, atol=1e-6)
    with pytest.raises(ValueError, match="status outputs"):
        with head.intervene([0.0, 1.0]):
            pass


def test_linear_status_term_is_one_shift_per_class():
    torch.manual_seed(0)
    head = CascadeMultiTaskHead(32, 1, shared_dims=[], age_dims=[], abnormal_dims=[8]).eval()
    with torch.no_grad():
        head.status_fc.weight.normal_()
    x = torch.randn(7, 32)
    with head.intervene(0.0):
        a = head(x)[:, 0]
    with head.intervene(1.0):
        b = head(x)[:, 0]
    assert float((b - a).std()) < 1e-5 and float((b - a).abs().mean()) > 0


# ------------------------------------------------- model, criterion, config
def test_model_hands_the_condition_to_a_cascade_head_and_criterion_supplies_it():
    model = NeuralTransformer(TransformerArchConfig(
        eeg_window_size=200, patch_size=200, in_chans=1, out_chans=8, num_classes=1, embed_dim=200,
        depth=2, num_heads=10, init_values=0.1, head_type="multitask",
        multitask_head={"shared_dims": [], "age_dims": [16], "abnormal_dims": [8], "cascade": True,
                        "teacher_forcing": 1.0, "class_names": ["status_abnormal", "pathology/a"]}))
    assert isinstance(model.head, CascadeMultiTaskHead)
    with torch.no_grad():
        model.head.status_fc.weight.normal_(std=0.5)
    x = torch.randn(3, 4, 1, 200)
    crit = MultiTaskAgeCriterion(nn.HuberLoss(), status_input=True)
    target = torch.tensor([[0.1, 1.0, 0.0], [0.2, 0.0, 1.0], [0.3, NAN, NAN]])
    cond = model_condition(crit, target)
    assert cond.shape == (3, 2)
    model.eval()
    assert torch.equal(model(x), model(x, condition=cond))          # evaluation ignores the labels
    model.train()
    for m in model.modules():                                       # no dropout / drop path noise
        if isinstance(m, nn.Dropout) or type(m).__name__ == "DropPath":
            m.eval()
    forced, free = model(x, condition=cond), model(x)
    assert not torch.allclose(forced[:2, 0], free[:2, 0])
    assert torch.allclose(forced[2], free[2], atol=1e-6)            # unknown label: predicted
    assert torch.isfinite(crit(forced, target).total)
    assert getattr(MultiTaskAgeCriterion(nn.HuberLoss()), "condition", None) is None
    with pytest.raises(ValueError, match="combined"):
        MultiTaskAgeCriterion(nn.HuberLoss(), age_input=True, status_input=True)


def test_config_validation():
    ok = FinetuneModelConfig(head_type="multitask", task="regression",
                             multitask_head=MultiTaskHeadConfig(cascade=True, teacher_forcing=0.5))
    ok.validate()
    with pytest.raises(ValueError, match="teacher_forcing"):
        FinetuneModelConfig(head_type="multitask", task="regression",
                            multitask_head=MultiTaskHeadConfig(cascade=True, teacher_forcing=1.5)).validate()


# ------------------------------------------------------------ end to end
STEMS = ["aaa_s001_t000", "bbb_s001_t000", "ccc_s001_t000", "ddd_s001_t000", "eee_s001_t000"]


def _run(tmp_path, **over):
    """P4's schedule (window epochs, one pool-only epoch, joint epochs with the
    per-window loss) with the cascade head and partly unknown class targets."""
    from labram.runs import run_finetune
    from test_mil_e2e import _cfg
    base = {"mil.pool": "gated", "mil.gated": False, "mil.score_input": "h", "trainer.epochs": 3,
            "mil.window_epochs": 1, "mil.window_minutes_per_epoch": 0.3334, "mil.window_bag_repeats": 2,
            "mil.window_batch_size": 4, "mil.freeze_encoder_epochs": 1, "mil.freeze_head": True,
            "mil.head_lr_scale": 5.0, "mil.window_loss_weight": 0.5, "mil.bag_repeats": 2,
            "mixup.enabled": True, "channel_drop.enabled": True, "channel_drop.prob": 0.0,
            "channel_drop.consistency_weight": 0.0, "model.use_mean_pooling": False,
            "model.head_type": "multitask", "data.multitask_targets": "multitask_targets_v1.npz",
            "model.multitask_head.cascade": True, "model.multitask_head.shared_dims": [],
            "model.multitask_head.age_dims": [16], "model.multitask_head.abnormal_dims": [8],
            "model.multitask_head.teacher_forcing": 0.5, "loss.pathology_reduction": "present"}
    base.update(over)
    cfg, out = _cfg(tmp_path, **base)
    root = pathlib.Path(cfg.data.data_path)
    np.savez(root / "multitask_targets_v1.npz", stems=np.array(STEMS),
             targets=np.array([[1, 0, 1], [0, NAN, NAN], [NAN, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float32),
             names=np.array(["status_abnormal", "pathology/a", "pathology/b"]))
    summary = run_finetune.main(cfg)
    run_dir = [d for d in glob.glob(str(out) + "*") if os.path.exists(os.path.join(d, "run_config.yaml"))][0]
    return summary, run_dir, root


def test_p4_schedule_trains_the_cascade_and_the_simulation_scores_it(tmp_path):
    import status_counterfactual as sc
    summary, run_dir, root = _run(tmp_path)
    assert summary["best_val_stats"]["mae"] > 0
    ckpt = [f for f in ("checkpoint-best.pth", "checkpoint.pth") if os.path.exists(os.path.join(run_dir, f))]
    ckpt = ckpt[0] if ckpt else os.path.basename(sorted(glob.glob(os.path.join(run_dir, "checkpoint*.pth")))[-1])
    model, cfg, bundle = sc.load_run(run_dir, str(root), ckpt, ["val", "test"], cv_fold=False, stage_dir="none")
    assert isinstance(model.head, CascadeMultiTaskHead)
    assert cfg.model.multitask_head.class_names == ["status_abnormal", "pathology/a", "pathology/b"]
    with torch.no_grad():                       # three epochs leave the status term near zero
        model.head.status_fc.weight.normal_(std=0.5)
    df = sc.simulate(model, bundle.val, bundle.ch_names, torch.device("cpu"), cfg.mil,
                     cfg.model.multitask_head.class_names, bundle.target_stats, batch_size=2, num_workers=0)
    assert list(df["recording"]) == ["ddd_s001_t000"]
    for col in ("pred_factual", "pred_label", "pred_normal", "pred_abnormal", "pred_a", "pred_b",
                "prob_status_abnormal", "prob_a", "true_status_abnormal", "true_b", "age"):
        assert col in df, col
    assert abs(float(df["age"][0]) - 45.0) < 1e-3                 # the fixture's val recording
    assert float(df["true_status_abnormal"][0]) == 1.0
    assert abs(float(df["pred_normal"][0]) - float(df["pred_abnormal"][0])) > 1e-4
    # the factual column is the model's own evaluation prediction
    from labram.data.bags import RecordingBagDataset, collate_bags
    from labram.train.train_mil import prepare
    batch = collate_bags([RecordingBagDataset(bundle.val, train=False)[0]])
    x4, ci, bag, y, _ = prepare(batch, torch.device("cpu"), bundle.ch_names, None, model.mil)
    with torch.no_grad():
        out, _, _ = model(x4, ci, bag=bag)
    mean, std = bundle.target_stats
    assert abs(float(out[0, 0]) * std + mean - float(df["pred_factual"][0])) < 1e-3


def test_summary_reports_shifts_per_group_and_suppresses_small_cells():
    import pandas as pd
    import status_counterfactual as sc
    rng = np.random.default_rng(0)
    n = 60
    status = np.r_[np.zeros(20), np.ones(30), np.full(10, np.nan)]
    df = pd.DataFrame({"recording": [f"r{i}" for i in range(n)], "subject": [f"s{i // 2}" for i in range(n)],
                       "family": ["harvard"] * 50 + ["temple"] * 10, "age": rng.uniform(20, 80, n),
                       "true_status_abnormal": status, "true_stroke": np.r_[np.zeros(45), np.ones(15)],
                       "prob_status_abnormal": rng.uniform(0, 1, n), "prob_stroke": rng.uniform(0, 1, n)})
    df["pred_factual"] = df["age"] + rng.normal(0, 3, n)
    df["pred_label"] = df["pred_factual"]
    df["pred_normal"] = df["pred_factual"] + np.where(status == 1, 2.0, 0.0)
    df["pred_abnormal"] = df["pred_factual"] - 1.0
    df["pred_stroke"] = df["pred_factual"] - 3.0
    t = sc.summarise(df, min_n=10, min_subjects=5, n_boot=200).set_index(["family", "kind", "group"])
    ab = t.loc[("all", "status", "abnormal")]
    assert ab["n"] == 30 and ab["n_subjects"] == 15
    assert abs(ab["shift_normal"] - 2.0) < 1e-9 and ab["shift_normal_lo"] <= 2.0 <= ab["shift_normal_hi"]
    assert abs(t.loc[("all", "status", "normal"), "shift_normal"]) < 1e-9
    assert abs(t.loc[("all", "pathology", "stroke"), "shift_stroke"] + 3.0) < 1e-9
    assert t.loc[("temple", "status", "unknown"), "n"] == 10                     # 5 subjects: reported
    small = sc.summarise(df, min_n=40, min_subjects=5, n_boot=50).set_index(["family", "kind", "group"])
    assert bool(small.loc[("all", "status", "abnormal"), "suppressed"]) and np.isnan(
        small.loc[("all", "status", "abnormal"), "n"])


def test_class_metrics_score_the_status_head_per_split_and_dataset():
    import pandas as pd
    import status_counterfactual as sc
    rng = np.random.default_rng(0)
    n = 80
    y = np.r_[np.zeros(30), np.ones(30), np.full(20, np.nan)]            # 20 recordings without a status
    stroke = np.r_[np.ones(12), np.zeros(68)]
    df = pd.DataFrame({"recording": [f"sub-{i}" for i in range(40)] + [f"aaaa{i}_s001_t000" for i in range(40)],
                       "true_status_abnormal": y, "prob_status_abnormal": np.where(y == 1, 0.9, 0.1),
                       "true_stroke": stroke, "prob_stroke": rng.uniform(0, 1, n)})
    t = sc.class_metrics({"test": df}).set_index(["split", "dataset", "target"])
    row = t.loc[("test", "all", "status_abnormal")]
    assert row["known"] == 60 and row["positives"] == 30 and row["roc_auc"] == 1.0   # unknown labels left out
    assert t.loc[("test", "HEEDB", "status_abnormal"), "known"] == 40                 # "sub-" stems are Harvard's
    assert ("test", "TUH", "status_abnormal") not in t.index                          # one label value only
    assert ("test", "TUH", "stroke") not in t.index and 0 <= t.loc[("test", "all", "stroke"), "roc_auc"] <= 1
    ref = t.reset_index().assign(run="E2P", roc_auc=0.8)
    j = sc.against_class_reference(t.reset_index(), ref).set_index(["split", "dataset", "target"])
    assert abs(j.loc[("test", "all", "status_abnormal"), "roc_auc_diff"] - 0.2) < 1e-9


def test_paired_mae_against_a_reference_run(tmp_path):
    import pandas as pd
    import status_counterfactual as sc
    (tmp_path / "analysis").mkdir()
    recs = [f"r{i}" for i in range(12)]
    age = np.arange(30.0, 42.0)
    for epoch, err in ((3, 4.0), (5, 2.0)):                 # epoch 5 is the best on validation
        for split in ("val", "test"):
            pd.DataFrame({"recording": np.repeat(recs, 2), "alpha": 0.5,
                          "window_pred": np.repeat(age + err, 2), "age": np.repeat(age, 2)}
                         ).to_parquet(tmp_path / "analysis" / f"{split}_bag_weights_epoch{epoch:02d}.parquet")
    ref = sc.reference_predictions(str(tmp_path), "test")
    assert np.allclose(ref.reindex(recs).to_numpy(), age + 2.0)
    df = pd.DataFrame({"recording": recs, "subject": recs, "age": age, "pred_factual": age - 1.0})
    r = sc.paired_mae(df, ref, n_boot=100)
    assert r["n"] == 12 and abs(r["mae_reference"] - 2.0) < 1e-9 and abs(r["diff"] + 1.0) < 1e-9


# ------------------------------------------- with the handcrafted window features (P4F)
def test_widened_head_keeps_its_weights_and_reads_the_new_columns():
    head = _head()                                           # reads z (32) and, in the status term, [z, e]
    wide = head.widened(8).eval()
    assert wide.in_features == 40 and wide.age_fc.in_features == 40
    assert wide.age[0].in_features == 40 + 16                # [z, features, status embedding]
    x, f = torch.randn(5, 32), torch.randn(5, 8)
    with torch.no_grad():                                    # zero feature columns: the old head's output
        for layer in (wide.age_fc, wide.abnormal[0], wide.age[0]):
            layer.weight[:, 32:40] = 0
    assert torch.allclose(wide(torch.cat((x, f), -1)), head.eval()(x), atol=1e-6)
    fresh = head.widened(8)
    assert float(fresh.age_fc.weight[:, 32:].abs().sum()) > 0
    assert fresh.teacher_forcing == head.teacher_forcing and fresh.detach_status == head.detach_status


def test_cascade_trains_on_class_token_plus_window_features_and_is_simulated(tmp_path):
    import status_counterfactual as sc
    summary, run_dir, root = _run(tmp_path, **{
        "data.drop_channels": ["A1", "A2", "T1", "T2"], "mil.window_features": "handcrafted",
        "mil.feature_dim": 8, "mil.feature_norm": "layernorm", "mil.feature_fit_batches": 3,
        "mil.window_minutes_per_epoch": 0.5, "mil.window_batch_size": 6})
    assert np.isfinite(summary["best_val_stats"]["mae"])
    model, cfg, bundle = sc.load_run(run_dir, str(root), "checkpoint-best.pth", ["val"], cv_fold=False,
                                     stage_dir="none")
    assert isinstance(model.head, CascadeMultiTaskHead)
    assert model.head.in_features == model.num_features + 8 == model.mil.pool.dim
    assert bool(model.window_feat.extract.fitted)
    df = sc.simulate(model, bundle.val, bundle.ch_names, torch.device("cpu"), cfg.mil,
                     cfg.model.multitask_head.class_names, bundle.target_stats, batch_size=2, num_workers=0)
    assert len(df) == 1 and np.isfinite(df[["pred_factual", "pred_normal", "pred_abnormal", "pred_a"]].to_numpy()).all()


def test_window_features_still_reject_other_heads(tmp_path):
    from labram.runs import run_finetune
    from test_mil_e2e import _cfg
    cfg, _ = _cfg(tmp_path, **{"mil.window_features": "handcrafted", "model.head_type": "mlp"})
    with pytest.raises(ValueError, match="cascade"):
        run_finetune.main(cfg)

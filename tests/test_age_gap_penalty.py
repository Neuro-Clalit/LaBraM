"""Age-gap covariance penalty (mil.age_gap_weight; labram/losses/regression.py)."""
import pytest
import torch

from labram.losses.regression import AgeGapCovariancePenalty


def _batch_cov(pred, target):
    e = pred - target
    return ((target - target.mean()) * (e - e.mean())).mean()


def test_value_is_the_squared_running_covariance_and_gradient_is_its_derivative():
    torch.manual_seed(0)
    target = torch.randn(16)
    pred = (0.6 * target + 0.1 * torch.randn(16)).requires_grad_(True)
    penalty = AgeGapCovariancePenalty(weight=3.0, momentum=0.9)
    loss, running = penalty(pred, target)
    c = float(_batch_cov(pred.detach(), target))
    assert running == pytest.approx(c, rel=1e-5)             # first step: bias-corrected = the batch value
    assert float(loss) == pytest.approx(3.0 * c ** 2, rel=1e-5)
    loss.backward()
    expected = 2 * 3.0 * c * (target - target.mean()) / len(target)     # d c_batch / d pred_i = (y_i - mean y) / B
    assert torch.allclose(pred.grad, expected, atol=1e-6)
    assert c < 0                                             # a shrunk prediction: error falls with the target


def test_running_mean_averages_steps_and_is_bias_corrected():
    torch.manual_seed(1)
    penalty = AgeGapCovariancePenalty(weight=0.0, momentum=0.99)
    seen = []
    for _ in range(400):
        target = torch.randn(8)
        pred = 0.7 * target + 0.2 * torch.randn(8)           # population covariance of target and error: -0.3
        loss, running = penalty(pred, target)
        seen.append(float(_batch_cov(pred, target)))
        assert float(loss) == 0.0 and not loss.requires_grad  # weight 0: a monitor only
    assert running == pytest.approx(-0.3 * 7 / 8, abs=0.04)  # the batch estimator divides by B, not B - 1
    assert torch.tensor(seen).std() > 0.1                    # one batch alone is far noisier
    assert penalty.steps == 400


def test_skipped_steps_do_not_move_the_running_value():
    penalty = AgeGapCovariancePenalty(weight=1.0)
    target = torch.tensor([0.0, 1.0, 2.0])
    _, first = penalty(0.5 * target, target)
    loss, running = penalty(torch.zeros(3), target, penalise=False)
    assert float(loss) == 0.0 and running == first and penalty.steps == 1
    loss, running = penalty(torch.zeros(1), torch.ones(1))   # one sample has no covariance
    assert float(loss) == 0.0 and running == first and penalty.steps == 1
    with pytest.raises(ValueError):
        AgeGapCovariancePenalty(weight=-1.0)
    with pytest.raises(ValueError):
        AgeGapCovariancePenalty(momentum=1.0)


@pytest.mark.parametrize("weight", [0.0, 1.0, 5.0])
def test_penalty_stretches_a_linear_predictor_as_the_closed_form(weight):
    """y = f + noise with Var(f) = rho2, Var(y) = 1. Fitting y_hat = b f on 0.5 * squared error +
    weight * Cov(y, y_hat - y)^2 gives b = (1 + 2 w) / (1 + 2 w rho2): 1 without the penalty (the
    error then falls with y), towards 1 / rho2 (no covariance left) as the weight grows."""
    torch.manual_seed(0)
    rho2, n = 0.8, 200_000
    f = torch.randn(n) * rho2 ** 0.5
    y = f + torch.randn(n) * (1 - rho2) ** 0.5
    b = torch.ones((), requires_grad=True)
    opt = torch.optim.SGD([b], lr=0.2)
    penalty = AgeGapCovariancePenalty(weight=weight, momentum=0.9)
    for _ in range(400):
        idx = torch.randint(0, n, (4096,))
        pred = b * f[idx]
        loss = 0.5 * ((pred - y[idx]) ** 2).mean() + penalty(pred, y[idx])[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(b) == pytest.approx((1 + 2 * weight) / (1 + 2 * weight * rho2), abs=0.02)
    assert penalty.covariance == pytest.approx(float(b) * rho2 - 1, abs=0.03)


def test_bag_training_runs_with_the_penalty_and_logs_the_covariance(tmp_path):
    import json
    import os

    from labram.runs import run_finetune
    from test_mil_e2e import _cfg
    cfg, out = _cfg(tmp_path, **{"mil.pool": "gated", "mil.gated": False, "mil.score_input": "h",
                                 "trainer.epochs": 3, "mil.window_epochs": 1, "mil.window_minutes_per_epoch": 0.3334,
                                 "mil.window_batch_size": 4, "mil.freeze_encoder_epochs": 1, "mil.freeze_head": True,
                                 "mil.window_loss_weight": 0.5, "mixup.enabled": True, "mil.age_gap_weight": 2.0})
    assert cfg.mil.age_gap_weight == 2.0 and cfg.mil.age_gap_momentum == 0.99
    assert run_finetune.main(cfg)["best_val_stats"]["mae"] > 0
    import glob
    rows = [json.loads(line) for line in open(glob.glob(os.path.join(str(out) + "*", "log.txt"))[0])]
    assert "train_age_gap_cov" not in rows[0]                # window epoch
    assert "train_age_gap_cov" not in rows[1]                # attention-only epoch: not penalised
    assert "train_age_gap_cov" in rows[2] and "train_age_gap_loss" in rows[2]

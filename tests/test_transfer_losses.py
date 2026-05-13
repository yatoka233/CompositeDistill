import torch

from compositedistill.base_objectives.losses import component_partial_likelihood_loss
from compositedistill.transfer_methods import (
    component_kl_breslow_loss,
    mse_distill_breslow_loss,
)


def test_component_kl_breslow_loss_is_finite_and_differentiable():
    log_risk = torch.tensor([0.2, -0.1, 0.3, -0.4], requires_grad=True)
    time = torch.tensor([1.0, 2.0, 2.0, 4.0])
    event = torch.tensor([1.0, 1.0, 0.0, 0.0])
    teacher_score = torch.tensor([0.5, -0.3, 0.1, -0.2])

    loss = component_kl_breslow_loss(
        log_risk,
        time,
        event,
        teacher_score,
        eta=2.0,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert log_risk.grad is not None
    assert torch.isfinite(log_risk.grad).all()


def test_mse_distill_breslow_loss_is_finite_and_differentiable():
    log_risk = torch.tensor([0.2, -0.1, 0.3, -0.4], requires_grad=True)
    time = torch.tensor([1.0, 2.0, 2.0, 4.0])
    event = torch.tensor([1.0, 1.0, 0.0, 0.0])
    teacher_score = torch.tensor([0.5, -0.3, 0.1, -0.2])

    loss = mse_distill_breslow_loss(
        log_risk,
        time,
        event,
        teacher_score,
        eta=2.0,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert log_risk.grad is not None
    assert torch.isfinite(log_risk.grad).all()


def test_transfer_losses_reduce_to_base_loss_when_eta_is_zero():
    log_risk = torch.tensor([0.2, -0.1, 0.3, -0.4])
    time = torch.tensor([1.0, 2.0, 2.0, 4.0])
    event = torch.tensor([1.0, 1.0, 0.0, 0.0])
    teacher_score = torch.tensor([0.5, -0.3, 0.1, -0.2])

    base = component_partial_likelihood_loss(log_risk, time, event)
    component_kl = component_kl_breslow_loss(
        log_risk,
        time,
        event,
        teacher_score,
        eta=0.0,
    )
    mse = mse_distill_breslow_loss(
        log_risk,
        time,
        event,
        teacher_score,
        eta=0.0,
    )

    torch.testing.assert_close(component_kl, base)
    torch.testing.assert_close(mse, base)

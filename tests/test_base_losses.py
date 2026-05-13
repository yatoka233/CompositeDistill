import torch

from compositedistill.base_objectives.losses import (
    component_partial_likelihood_loss,
    cox_breslow_loss,
)


def test_component_partial_likelihood_loss_is_finite_and_differentiable():
    log_risk = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
    time = torch.tensor([1.0, 2.0, 3.0])
    event = torch.tensor([1.0, 0.0, 0.0])

    loss = component_partial_likelihood_loss(log_risk, time, event)
    loss.backward()

    assert torch.isfinite(loss)
    assert log_risk.grad is not None
    assert torch.isfinite(log_risk.grad).all()


def test_cox_breslow_loss_is_compatibility_alias():
    log_risk = torch.tensor([0.2, -0.1, 0.3])
    time = torch.tensor([1.0, 2.0, 3.0])
    event = torch.tensor([1.0, 0.0, 0.0])

    torch.testing.assert_close(
        cox_breslow_loss(log_risk, time, event),
        component_partial_likelihood_loss(log_risk, time, event),
    )

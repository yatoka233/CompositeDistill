from __future__ import annotations

import torch
from torch import Tensor


def component_partial_likelihood_loss(
    log_risk: Tensor,
    time: Tensor,
    event: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """Negative local partial log-likelihood for one component.

    In the paper, Cox, NCC, and matched NCC differ in how their comparability
    sets are built. Once a component is fixed, each objective uses the same
    locally normalized partial-likelihood form over that component.

    - Cox calls this on the full cohort risk-set representation.
    - NCC calls this separately on each sampled case-control risk set.
    - Matched NCC calls this separately on each matched sampled risk set.

    The inputs are sorted internally by increasing time. Breslow tie handling is
    used when multiple events share a time within the component.
    """

    log_risk = log_risk.view(-1)
    time = time.view(-1)
    event = event.view(-1).float()

    if log_risk.numel() == 0:
        raise ValueError("component_partial_likelihood_loss received an empty batch.")

    order = torch.argsort(time, descending=False)
    log_risk = log_risk.index_select(0, order)
    time = time.index_select(0, order)
    event = event.index_select(0, order)

    if torch.sum(event) <= 0:
        return log_risk.sum() * 0.0

    log_risk_per_row = torch.logcumsumexp(log_risk.flip(0), dim=0).flip(0)
    _, counts = torch.unique_consecutive(time, return_counts=True)
    group_starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]]).long()
    group_ids = torch.repeat_interleave(torch.arange(counts.numel(), device=time.device), counts)

    event_log_risk_sum = torch.zeros(counts.numel(), dtype=log_risk.dtype, device=log_risk.device)
    event_count = torch.zeros(counts.numel(), dtype=log_risk.dtype, device=log_risk.device)
    event_log_risk_sum.scatter_add_(0, group_ids, event * log_risk)
    event_count.scatter_add_(0, group_ids, event)

    log_risk_at_event_time = log_risk_per_row[group_starts] + eps * 0.0
    nll = -(event_log_risk_sum - event_count * log_risk_at_event_time).sum()
    return nll / log_risk.shape[0]


def cox_breslow_loss(
    log_risk: Tensor,
    time: Tensor,
    event: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """Backward-compatible Cox name for ``component_partial_likelihood_loss``.

    The release code uses ``component_partial_likelihood_loss`` internally to
    make clear that NCC and matched NCC reuse this local component criterion
    after their comparability sets have been sampled or matched.
    """

    return component_partial_likelihood_loss(log_risk, time, event, eps=eps)

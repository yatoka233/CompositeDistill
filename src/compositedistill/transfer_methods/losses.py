from __future__ import annotations

import torch
from torch import Tensor

from compositedistill.base_objectives.losses import component_partial_likelihood_loss


def component_kl_breslow_loss(
    log_risk: Tensor,
    time: Tensor,
    event: Tensor,
    teacher_score: Tensor,
    *,
    eta: float | Tensor,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> Tensor:
    """Base component loss plus component-wise KL teacher alignment.

    For NCC and matched NCC this function is called on one sampled or matched
    comparability set at a time. For Cox it is called on the full risk-set
    objective. The teacher and student scores are locally normalized over the
    same risk-set suffixes, so the transfer target is relative risk within the
    component rather than an absolute event probability.
    """

    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    log_risk, time, event, teacher_score = _sort_survival_tensors(
        log_risk,
        time,
        event,
        teacher_score,
    )
    eta_t = torch.as_tensor(eta, dtype=log_risk.dtype, device=log_risk.device)
    base_nll = component_partial_likelihood_loss(log_risk, time, event) * log_risk.numel()

    if torch.sum(event) <= 0:
        return base_nll / log_risk.numel()

    group_starts, event_count = _event_group_info(time, event)
    teacher_for_kl = teacher_score / temperature
    student_for_kl = log_risk / temperature
    teacher_centered = teacher_for_kl - teacher_for_kl.max()
    student_centered = student_for_kl - student_for_kl.max()

    # The loss is evaluated on suffix risk sets after sorting by time. The
    # suffix sums below give the normalizing constants for every event time.
    teacher_num = torch.exp(teacher_centered)
    student_num = torch.exp(student_centered)
    teacher_den = _suffix_sum(teacher_num)
    student_den = _suffix_sum(student_num)

    teacher_weighted_log_teacher = _suffix_sum(teacher_num * teacher_centered)
    teacher_weighted_log_student = _suffix_sum(teacher_num * student_centered)

    teacher_den_g = teacher_den[group_starts].clamp_min(eps)
    student_den_g = student_den[group_starts].clamp_min(eps)
    kl_g = (
        (teacher_weighted_log_teacher[group_starts] - teacher_weighted_log_student[group_starts])
        / teacher_den_g
        - torch.log(teacher_den_g)
        + torch.log(student_den_g)
    )
    kl = torch.sum(kl_g * event_count)
    return (base_nll + eta_t * kl) / (1.0 + eta_t) / log_risk.numel()


def mse_distill_breslow_loss(
    log_risk: Tensor,
    time: Tensor,
    event: Tensor,
    teacher_score: Tensor,
    *,
    eta: float | Tensor,
) -> Tensor:
    """Base component loss plus MSE risk-score matching baseline.

    Unlike ComponentKL, this baseline matches raw risk scores. It is useful as a
    comparison because it does not respect the local normalization structure.
    """

    log_risk, time, event, teacher_score = _sort_survival_tensors(
        log_risk,
        time,
        event,
        teacher_score,
    )
    eta_t = torch.as_tensor(eta, dtype=log_risk.dtype, device=log_risk.device)
    base_nll = component_partial_likelihood_loss(log_risk, time, event) * log_risk.numel()
    mse = torch.sum((log_risk - teacher_score) ** 2)
    return (base_nll + eta_t * mse) / (1.0 + eta_t) / log_risk.numel()


def _sort_survival_tensors(
    log_risk: Tensor,
    time: Tensor,
    event: Tensor,
    teacher_score: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    log_risk = log_risk.view(-1)
    time = time.view(-1)
    event = event.view(-1).float()
    teacher_score = teacher_score.view(-1).to(dtype=log_risk.dtype, device=log_risk.device)
    if not (log_risk.numel() == time.numel() == event.numel() == teacher_score.numel()):
        raise ValueError("log_risk, time, event, and teacher_score must have the same length.")
    order = torch.argsort(time, descending=False)
    return (
        log_risk.index_select(0, order),
        time.index_select(0, order),
        event.index_select(0, order),
        teacher_score.index_select(0, order),
    )


def _event_group_info(time: Tensor, event: Tensor) -> tuple[Tensor, Tensor]:
    _, counts = torch.unique_consecutive(time, return_counts=True)
    group_starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]]).long()
    group_ids = torch.repeat_interleave(torch.arange(counts.numel(), device=time.device), counts)
    event_count = torch.zeros(counts.numel(), dtype=event.dtype, device=event.device)
    event_count.scatter_add_(0, group_ids, event)
    return group_starts, event_count


def _suffix_sum(value: Tensor) -> Tensor:
    return torch.flip(torch.cumsum(torch.flip(value, dims=(0,)), dim=0), dims=(0,))

from __future__ import annotations

import numpy as np
import torch

from compositedistill.base_objectives.losses import component_partial_likelihood_loss


def concordance_index(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> float:
    """Harrell-style C-index for right-censored data.

    Higher risk scores are interpreted as earlier failure risk.
    """

    event = np.asarray(event).astype(bool)
    time = np.asarray(time, dtype=float)
    risk_score = np.asarray(risk_score, dtype=float)
    _validate_metric_inputs(event, time, risk_score)

    concordant = 0.0
    comparable = 0.0
    n = len(time)
    for i in range(n):
        if not event[i]:
            continue
        for j in range(n):
            if time[i] >= time[j]:
                continue
            comparable += 1.0
            if risk_score[i] > risk_score[j]:
                concordant += 1.0
            elif risk_score[i] == risk_score[j]:
                concordant += 0.5

    return float(concordant / comparable) if comparable > 0 else float("nan")


def stratified_concordance_index(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    strata: np.ndarray,
) -> float:
    """Pair-count-weighted C-index computed within strata."""

    event = np.asarray(event)
    time = np.asarray(time, dtype=float)
    risk_score = np.asarray(risk_score, dtype=float)
    strata = np.asarray(strata)
    if strata.ndim == 1:
        strata = strata.reshape(-1, 1)
    _validate_metric_inputs(event, time, risk_score)
    if strata.shape[0] != len(time):
        raise ValueError("strata must have the same number of rows as event/time/risk_score.")

    keys = _row_keys(strata)
    groups: dict[tuple[object, ...], list[int]] = {}
    for idx, key in enumerate(keys):
        groups.setdefault(key, []).append(idx)

    total_pairs = 0.0
    weighted_sum = 0.0
    for indices in groups.values():
        mask = np.asarray(indices, dtype=np.int64)
        pairs = comparable_pair_count(event[mask], time[mask])
        if pairs == 0:
            continue
        c_index = concordance_index(event[mask], time[mask], risk_score[mask])
        weighted_sum += c_index * pairs
        total_pairs += pairs

    return float(weighted_sum / total_pairs) if total_pairs > 0 else float("nan")


def comparable_pair_count(event: np.ndarray, time: np.ndarray) -> int:
    """Count comparable Harrell C-index pairs."""

    event = np.asarray(event).astype(bool)
    time = np.asarray(time, dtype=float)
    pairs = 0
    for i in range(len(time)):
        if event[i]:
            pairs += int(np.sum(time[i] < time))
    return pairs


def predictive_deviance(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> float:
    """Cox-style negative partial log-likelihood for fitted risk scores."""

    loss = component_partial_likelihood_loss(
        torch.as_tensor(np.asarray(risk_score), dtype=torch.float32),
        torch.as_tensor(np.asarray(time), dtype=torch.float32),
        torch.as_tensor(np.asarray(event), dtype=torch.float32),
    )
    return float(loss.detach().cpu())


def stratified_predictive_deviance(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    strata: np.ndarray,
) -> float:
    """Stratified component partial-likelihood deviance.

    This computes the local negative partial log-likelihood within each stratum
    and aggregates on the same per-sample scale as ``predictive_deviance``.
    """

    event = np.asarray(event)
    time = np.asarray(time, dtype=float)
    risk_score = np.asarray(risk_score, dtype=float)
    strata = np.asarray(strata)
    if strata.ndim == 1:
        strata = strata.reshape(-1, 1)
    _validate_metric_inputs(event, time, risk_score)
    if strata.shape[0] != len(time):
        raise ValueError("strata must have the same number of rows as event/time/risk_score.")

    keys = _row_keys(strata)
    groups: dict[tuple[object, ...], list[int]] = {}
    for idx, key in enumerate(keys):
        groups.setdefault(key, []).append(idx)

    total_nll = 0.0
    for indices in groups.values():
        idx = np.asarray(indices, dtype=np.int64)
        group_loss = component_partial_likelihood_loss(
            torch.as_tensor(risk_score[idx], dtype=torch.float32),
            torch.as_tensor(time[idx], dtype=torch.float32),
            torch.as_tensor(event[idx], dtype=torch.float32),
        )
        total_nll += float(group_loss.detach().cpu()) * len(idx)

    return float(total_nll / len(time)) if len(time) > 0 else float("nan")


def _validate_metric_inputs(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> None:
    if len(event) != len(time) or len(event) != len(risk_score):
        raise ValueError("event, time, and risk_score must have the same length.")


def _row_keys(values: np.ndarray) -> list[tuple[object, ...]]:
    return [tuple(row.tolist()) for row in np.asarray(values)]

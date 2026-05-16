from __future__ import annotations

import numpy as np
import torch
from sksurv.metrics import (
    cumulative_dynamic_auc,
    integrated_brier_score as sksurv_integrated_brier_score,
)
from sksurv.util import Surv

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


def time_dependent_auc(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    *,
    times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Time-dependent AUC curve and mean AUC from risk scores.

    This mirrors the paper-code evaluation path, using the same cohort as the
    censoring reference and evaluation set. Higher risk scores mean earlier
    failure risk.
    """

    event = np.asarray(event).astype(bool)
    time = np.asarray(time, dtype=float)
    risk_score = np.asarray(risk_score, dtype=float)
    _validate_metric_inputs(event, time, risk_score)
    times = _default_time_grid(event, time) if times is None else np.asarray(times, dtype=float)
    y = Surv.from_arrays(event, time)
    auc, mean_auc_value = cumulative_dynamic_auc(y, y, risk_score, times)
    return times, np.asarray(auc, dtype=float), float(mean_auc_value)


def mean_auc(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    *,
    times: np.ndarray | None = None,
) -> float:
    """Mean time-dependent AUC from risk scores."""

    _, _, mean_auc_value = time_dependent_auc(event, time, risk_score, times=times)
    return mean_auc_value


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


def integrated_brier_score_from_risk(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    *,
    times: np.ndarray | None = None,
) -> float:
    """Integrated Brier score from Cox-style risk scores.

    The public helper follows the original experiment utility: estimate a
    Breslow baseline survival curve from the same evaluated cohort, transform
    each risk score into a survival curve, and pass the resulting probability
    matrix to scikit-survival's IBS implementation.
    """

    event = np.asarray(event).astype(bool)
    time = np.asarray(time, dtype=float)
    risk_score = np.asarray(risk_score, dtype=float)
    _validate_metric_inputs(event, time, risk_score)
    times = _default_time_grid(event, time, n_times=100) if times is None else np.asarray(times, dtype=float)
    survival_probabilities = _breslow_survival_probabilities(event, time, risk_score, times)
    y = Surv.from_arrays(event, time)
    return float(sksurv_integrated_brier_score(y, y, survival_probabilities, times))


def _validate_metric_inputs(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> None:
    if len(event) != len(time) or len(event) != len(risk_score):
        raise ValueError("event, time, and risk_score must have the same length.")
    if len(event) == 0:
        raise ValueError("metric inputs must not be empty.")
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(risk_score)):
        raise ValueError("time and risk_score must be finite.")


def _row_keys(values: np.ndarray) -> list[tuple[object, ...]]:
    return [tuple(row.tolist()) for row in np.asarray(values)]


def _default_time_grid(event: np.ndarray, time: np.ndarray, *, n_times: int = 5) -> np.ndarray:
    event_times = np.unique(time[event])
    lower = float(np.min(time))
    upper = float(np.max(time))
    if event_times.size == 0 or lower >= upper:
        raise ValueError("time-dependent metrics require at least one event and a time range.")

    if n_times <= 5:
        quantiles = np.linspace(0.1, 0.9, min(n_times, event_times.size))
        times = np.unique(np.quantile(event_times, quantiles))
    else:
        times = np.linspace(lower, lower + 0.8 * (upper - lower), n_times)

    upper_open = np.nextafter(upper, lower)
    times = times[(times > lower) & (times < upper_open)]
    if times.size == 0:
        midpoint = lower + (upper_open - lower) / 2.0
        if not lower < midpoint < upper:
            raise ValueError("could not construct a valid time grid.")
        times = np.asarray([midpoint], dtype=float)
    return times.astype(float)


def _breslow_survival_probabilities(
    event: np.ndarray,
    time: np.ndarray,
    risk_score: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    order = np.argsort(time, kind="mergesort")
    time_sorted = time[order]
    event_sorted = event[order]
    risk_sorted = np.clip(risk_score[order], -50.0, 50.0)
    exp_risk = np.exp(risk_sorted)

    unique_times = np.unique(time_sorted)
    cumulative_hazard = np.zeros_like(unique_times, dtype=float)
    running_hazard = 0.0
    for pos, current_time in enumerate(unique_times):
        events_at_time = np.sum(event_sorted[time_sorted == current_time])
        if events_at_time > 0:
            risk_set = time_sorted >= current_time
            denominator = np.sum(exp_risk[risk_set])
            if denominator > 0:
                running_hazard += float(events_at_time / denominator)
        cumulative_hazard[pos] = running_hazard

    lookup = np.searchsorted(unique_times, times, side="right") - 1
    baseline_cumulative_hazard = np.zeros_like(times, dtype=float)
    valid = lookup >= 0
    baseline_cumulative_hazard[valid] = cumulative_hazard[lookup[valid]]
    baseline_survival = np.clip(np.exp(-baseline_cumulative_hazard), 1e-12, 1.0)

    survival_probabilities = np.exp(
        np.log(baseline_survival)[None, :] * np.exp(np.clip(risk_score, -50.0, 50.0))[:, None]
    )
    return np.clip(survival_probabilities, 0.0, 1.0)

from __future__ import annotations

import numpy as np


def sample_matched_ncc_strata(
    event: np.ndarray,
    time: np.ndarray,
    match_values: np.ndarray,
    n_controls: int,
    *,
    seed: int = 42,
    event_code: int = 1,
    exclude_failures_at_same_time: bool = True,
    use_ge_riskset: bool = True,
) -> list[list[int]]:
    """Sample matched NCC comparability sets.

    Controls are restricted to the same matching pattern as the case.
    ``match_values`` can be one-dimensional or two-dimensional.
    Returns original row indices as ``[[case, control_1, ...], ...]``.
    """

    if n_controls < 1:
        raise ValueError("n_controls must be at least 1.")

    event = np.asarray(event)
    time = np.asarray(time)
    match_values = np.asarray(match_values)
    if match_values.ndim == 1:
        match_values = match_values.reshape(-1, 1)
    if event.shape[0] != time.shape[0] or event.shape[0] != match_values.shape[0]:
        raise ValueError("event, time, and match_values must have the same number of rows.")

    rng = np.random.default_rng(seed)
    order = np.argsort(time, kind="mergesort")
    time_sorted = time[order]
    event_sorted = event[order] == event_code
    match_sorted = match_values[order]
    n = len(time_sorted)

    # Group sorted positions by exact matching pattern. A control must be both
    # at risk and in the same group as the case.
    keys = _row_keys(match_sorted)
    groups: dict[tuple[object, ...], list[int]] = {}
    for idx, key in enumerate(keys):
        groups.setdefault(key, []).append(idx)
    group_arrays = {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}

    strata: list[list[int]] = []
    for case_pos in np.where(event_sorted)[0]:
        case_time = time_sorted[case_pos]
        same_match_positions = group_arrays[keys[case_pos]]
        if use_ge_riskset:
            start = case_pos
        else:
            start = np.searchsorted(time_sorted, case_time, side="right")

        # ``same_match_positions`` is sorted, so searchsorted gives the first
        # matched subject that is also in the risk-set suffix.
        group_start = np.searchsorted(same_match_positions, start, side="left")
        pool = same_match_positions[group_start:]
        pool = pool[pool != case_pos]
        if exclude_failures_at_same_time and pool.size:
            same_time = time_sorted[pool] == case_time
            pool = pool[~(same_time & event_sorted[pool])]
        if pool.size == 0:
            continue

        chosen = rng.choice(pool, size=min(n_controls, pool.size), replace=False)
        strata.append([int(order[case_pos]), *map(int, order[chosen])])

    return strata


def _row_keys(values: np.ndarray) -> list[tuple[object, ...]]:
    return [tuple(row.tolist()) for row in np.asarray(values)]

from __future__ import annotations

import numpy as np


def sample_ncc_strata(
    event: np.ndarray,
    time: np.ndarray,
    n_controls: int,
    *,
    seed: int = 42,
    event_code: int = 1,
    exclude_failures_at_same_time: bool = True,
    use_ge_riskset: bool = True,
) -> list[list[int]]:
    """Sample NCC comparability sets around observed failures.

    Returns original row indices as ``[[case, control_1, ...], ...]``.
    Each failure becomes one component. Controls are sampled from individuals
    still at risk at the case time, matching the NCC approximation used by the
    public examples.
    """

    if n_controls < 1:
        raise ValueError("n_controls must be at least 1.")

    event = np.asarray(event)
    time = np.asarray(time)
    if event.shape[0] != time.shape[0]:
        raise ValueError("event and time must have the same length.")

    rng = np.random.default_rng(seed)
    order = np.argsort(time, kind="mergesort")
    time_sorted = time[order]
    event_sorted = event[order] == event_code
    n = len(time_sorted)

    strata: list[list[int]] = []
    for case_pos in np.where(event_sorted)[0]:
        case_time = time_sorted[case_pos]
        # In sorted-time coordinates, the risk set is a suffix of the cohort.
        # The default includes subjects tied at the case time, then removes the
        # case itself below.
        if use_ge_riskset:
            risk_pool = np.arange(case_pos, n, dtype=np.int64)
        else:
            start = np.searchsorted(time_sorted, case_time, side="right")
            risk_pool = np.arange(start, n, dtype=np.int64)

        pool = risk_pool[risk_pool != case_pos]
        if exclude_failures_at_same_time and pool.size:
            # Other failures at exactly the case time are not used as controls.
            same_time = time_sorted[pool] == case_time
            pool = pool[~(same_time & event_sorted[pool])]
        if pool.size == 0:
            continue

        chosen = rng.choice(pool, size=min(n_controls, pool.size), replace=False)
        strata.append([int(order[case_pos]), *map(int, order[chosen])])

    return strata

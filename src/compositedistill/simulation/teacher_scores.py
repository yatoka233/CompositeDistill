from __future__ import annotations

import numpy as np


def simulated_teacher_risk_score(
    X: np.ndarray,
    *,
    beta: tuple[float, float, float] = (8.0, 10.0, 12.0),
    standardize: bool = True,
) -> np.ndarray:
    """Oracle-style teacher risk score for the staged simulation examples.

    The data generator uses the quadratic signal as an event-time scale, so the
    risk direction is the negative of that signal: larger values mean earlier
    expected failure.
    """

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] < 12:
        raise ValueError("simulated_teacher_risk_score expects at least 12 feature columns.")

    z1 = X[:, 0:4].sum(axis=1)
    z2 = X[:, 4:8].sum(axis=1)
    z3 = X[:, 8:12].sum(axis=1)
    scale_signal = (beta[0] * z1) ** 2 + (beta[1] * z2) ** 2 + (beta[2] * z3) ** 2
    score = -scale_signal.astype(np.float32)
    if standardize:
        score = (score - score.mean()) / (score.std() + 1e-8)
    return score.astype(np.float32)

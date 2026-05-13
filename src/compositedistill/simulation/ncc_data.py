from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_ncc_survival_data(
    n: int,
    *,
    n_features: int = 12,
    beta: tuple[float, float, float] = (8.0, 10.0, 12.0),
    censor_max: float = 100.0,
    seed: int = 1234,
) -> pd.DataFrame:
    """Generate the simulation-style survival data used by public examples."""

    if n_features != 12:
        raise ValueError("The staged simulation generator currently expects n_features=12.")

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n_features))
    z1 = x[:, 0:4].sum(axis=1)
    z2 = x[:, 4:8].sum(axis=1)
    z3 = x[:, 8:12].sum(axis=1)
    rate_scale = (beta[0] * z1) ** 2 + (beta[1] * z2) ** 2 + (beta[2] * z3) ** 2
    event_time = rng.exponential(scale=np.maximum(rate_scale, 1e-8))
    censor_time = rng.uniform(0.0, censor_max, size=n)
    observed_time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(int)

    data = pd.DataFrame(x, columns=[f"X{i + 1}" for i in range(n_features)])
    data["duration"] = observed_time
    data["event"] = event
    return data


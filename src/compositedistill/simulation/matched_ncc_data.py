from __future__ import annotations

import numpy as np
import pandas as pd

from compositedistill.simulation.ncc_data import simulate_ncc_survival_data


def simulate_matched_ncc_survival_data(
    n: int,
    *,
    seed: int = 1234,
) -> pd.DataFrame:
    """Generate survival data with simple simulated matching variables."""

    data = simulate_ncc_survival_data(n, seed=seed)
    rng = np.random.default_rng(seed + 17)
    data["match_age_group"] = rng.integers(0, 3, size=n)
    data["match_binary"] = rng.integers(0, 2, size=n)
    return data


from __future__ import annotations

from dataclasses import dataclass

from compositedistill.base_objectives._base import BaseObjective


@dataclass(frozen=True)
class NCCObjective(BaseObjective):
    """Sampled nested case-control student objective."""

    n_controls: int = 16
    event_code: int = 1
    exclude_failures_at_same_time: bool = True
    use_ge_riskset: bool = True
    name: str = "ncc"

    def __post_init__(self) -> None:
        if self.n_controls < 1:
            raise ValueError("n_controls must be at least 1 for an NCC objective.")


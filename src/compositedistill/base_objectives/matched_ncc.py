from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from compositedistill.base_objectives._base import BaseObjective


@dataclass(frozen=True)
class MatchedNCCObjective(BaseObjective):
    """Matched nested case-control student objective."""

    n_controls: int = 16
    match_columns: Sequence[str] = field(default_factory=tuple)
    event_code: int = 1
    exclude_failures_at_same_time: bool = True
    use_ge_riskset: bool = True
    name: str = "matched_ncc"

    def __post_init__(self) -> None:
        if self.n_controls < 1:
            raise ValueError("n_controls must be at least 1 for a matched NCC objective.")
        if not self.match_columns:
            raise ValueError("match_columns must be provided for a matched NCC objective.")


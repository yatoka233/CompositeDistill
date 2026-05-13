from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ObjectiveName = Literal["cox", "ncc", "matched_ncc"]


@dataclass(frozen=True)
class BaseObjective:
    """Configuration for the student's undistilled objective."""

    name: ObjectiveName

    @property
    def uses_strata(self) -> bool:
        return self.name in {"ncc", "matched_ncc"}


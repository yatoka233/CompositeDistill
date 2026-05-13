from __future__ import annotations

from dataclasses import dataclass

from compositedistill.base_objectives._base import BaseObjective


@dataclass(frozen=True)
class CoxObjective(BaseObjective):
    """Full Cox / DeepSurv-style student objective.

    This is supported as a special case, teacher/student option, and comparison
    objective. The primary release story remains NCC and matched NCC.
    """

    name: str = "cox"


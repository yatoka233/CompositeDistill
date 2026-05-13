"""Base student objectives used without or with transfer methods."""

from compositedistill.base_objectives.cox import CoxObjective
from compositedistill.base_objectives.matched_ncc import MatchedNCCObjective
from compositedistill.base_objectives.ncc import NCCObjective

__all__ = ["CoxObjective", "NCCObjective", "MatchedNCCObjective"]


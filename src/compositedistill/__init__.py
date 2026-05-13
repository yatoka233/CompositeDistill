"""CompositeDistill public package scaffold.

The release API is organized around NCC and matched NCC students. Cox is
available as a supported special case and comparison objective.
"""

from compositedistill.base_objectives import CoxObjective, MatchedNCCObjective, NCCObjective
from compositedistill.models import RiskMLP
from compositedistill.transfer_methods import ComponentKL, CoxKL, FineTune, MSEDistill
from compositedistill.workflows import (
    StudentTrainer,
    fit_component_kl_with_eta_selection,
    fit_source_teacher,
    make_train_validation_test_split,
    select_component_kl_eta,
)

__all__ = [
    "CoxObjective",
    "NCCObjective",
    "MatchedNCCObjective",
    "ComponentKL",
    "MSEDistill",
    "FineTune",
    "CoxKL",
    "RiskMLP",
    "StudentTrainer",
    "make_train_validation_test_split",
    "fit_source_teacher",
    "select_component_kl_eta",
    "fit_component_kl_with_eta_selection",
]

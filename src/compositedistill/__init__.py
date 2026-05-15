"""CompositeDistill public package scaffold.

The release API is organized around NCC and matched NCC students. Cox is
available as a supported special case and comparison objective.
"""

from compositedistill.base_objectives import CoxObjective, MatchedNCCObjective, NCCObjective
from compositedistill.models import RiskMLP
from compositedistill.transfer_methods import ComponentKL, CoxKL, FineTune, MSEDistill
from compositedistill.workflows import (
    DistillationHyperparameterSpace,
    NNHyperparameterSpace,
    StudentTrainer,
    evaluate_fit_on_split,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher,
    fit_source_teacher_with_optuna,
    fit_target_only_with_optuna_selection,
    make_train_validation_test_split,
    optuna_fit_to_dict,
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
    "NNHyperparameterSpace",
    "DistillationHyperparameterSpace",
    "evaluate_fit_on_split",
    "make_train_validation_test_split",
    "fit_source_teacher",
    "fit_source_teacher_with_optuna",
    "fit_target_only_with_optuna_selection",
    "fit_component_kl_with_optuna_selection",
    "optuna_fit_to_dict",
]

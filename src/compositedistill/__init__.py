"""CompositeDistill public package scaffold.

The release API is organized around NCC and matched NCC students. Cox is
available as a supported special case and comparison objective.
"""

from compositedistill.base_objectives import CoxObjective, MatchedNCCObjective, NCCObjective
from compositedistill.evaluation import (
    integrated_brier_score_from_risk,
    mean_auc,
    time_dependent_auc,
)
from compositedistill.models import RiskMLP
from compositedistill.transfer_methods import ComponentKL, CoxKL, FineTune, MSEDistill
from compositedistill.utils import write_results
from compositedistill.workflows import (
    DistillationHyperparameterSpace,
    NNHyperparameterSpace,
    StudentTrainer,
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher,
    fit_source_teacher_with_optuna,
    fit_target_only_with_optuna_selection,
    make_train_validation_split,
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
    "time_dependent_auc",
    "mean_auc",
    "integrated_brier_score_from_risk",
    "write_results",
    "StudentTrainer",
    "NNHyperparameterSpace",
    "DistillationHyperparameterSpace",
    "evaluate_fit",
    "make_train_validation_split",
    "fit_source_teacher",
    "fit_source_teacher_with_optuna",
    "fit_target_only_with_optuna_selection",
    "fit_component_kl_with_optuna_selection",
    "optuna_fit_to_dict",
]

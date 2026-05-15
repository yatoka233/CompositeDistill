"""High-level training workflow configuration."""

from compositedistill.workflows.student import StudentTrainer
from compositedistill.workflows.optuna_tuning import (
    DistillationHyperparameters,
    DistillationHyperparameterSpace,
    NNHyperparameters,
    NNHyperparameterSpace,
    OptunaComponentKLWorkflowResult,
    OptunaStageResult,
    SourceTeacherOptunaResult,
    TargetOnlyOptunaResult,
    TrainValidationSplit,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher_with_optuna,
    fit_target_only_with_optuna_selection,
    make_train_validation_split,
    optuna_result_to_dict,
)
from compositedistill.workflows.teacher_student import (
    ComponentKLWorkflowResult,
    SplitIndices,
    fit_source_teacher,
    make_train_validation_test_split,
)

__all__ = [
    "StudentTrainer",
    "SplitIndices",
    "ComponentKLWorkflowResult",
    "TrainValidationSplit",
    "NNHyperparameters",
    "DistillationHyperparameters",
    "NNHyperparameterSpace",
    "DistillationHyperparameterSpace",
    "OptunaStageResult",
    "OptunaComponentKLWorkflowResult",
    "TargetOnlyOptunaResult",
    "SourceTeacherOptunaResult",
    "make_train_validation_split",
    "make_train_validation_test_split",
    "fit_source_teacher",
    "fit_source_teacher_with_optuna",
    "fit_target_only_with_optuna_selection",
    "fit_component_kl_with_optuna_selection",
    "optuna_result_to_dict",
]

"""High-level training workflow configuration."""

from compositedistill.workflows.student import StudentTrainer
from compositedistill.workflows.teacher_student import (
    ComponentKLWorkflowResult,
    EtaSelectionResult,
    SplitIndices,
    fit_component_kl_with_eta_selection,
    fit_source_teacher,
    make_train_validation_test_split,
    select_component_kl_eta,
)

__all__ = [
    "StudentTrainer",
    "SplitIndices",
    "EtaSelectionResult",
    "ComponentKLWorkflowResult",
    "make_train_validation_test_split",
    "fit_source_teacher",
    "select_component_kl_eta",
    "fit_component_kl_with_eta_selection",
]

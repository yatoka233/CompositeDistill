from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import nn

from compositedistill.base_objectives._base import BaseObjective
from compositedistill.workflows.student import StudentTrainer


@dataclass(frozen=True)
class SplitIndices:
    """Row indices for a target-cohort train/validation/test split.

    We keep indices instead of materialized arrays so the same split can be
    applied consistently to features, outcomes, teacher scores, and matching
    variables.
    """

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


@dataclass
class ComponentKLWorkflowResult:
    """Result of a teacher-guided ComponentKL workflow."""

    split_indices: SplitIndices
    final_trainer: StudentTrainer
    test_metrics: dict[str, float]


def make_train_validation_test_split(
    n_samples: int,
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 42,
    shuffle: bool = True,
) -> SplitIndices:
    """Create deterministic target train/validation/test indices."""

    if n_samples < 3:
        raise ValueError("n_samples must be at least 3.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1.")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(indices)

    n_test = max(1, int(round(n_samples * test_fraction)))
    n_validation = max(1, int(round(n_samples * validation_fraction)))
    n_train = n_samples - n_validation - n_test
    if n_train < 1:
        raise ValueError("split fractions leave no training rows.")

    return SplitIndices(
        train=np.sort(indices[:n_train]),
        validation=np.sort(indices[n_train : n_train + n_validation]),
        test=np.sort(indices[n_train + n_validation :]),
    )


def fit_source_teacher(
    base_objective: BaseObjective,
    X_source: np.ndarray,
    event_source: np.ndarray,
    time_source: np.ndarray,
    *,
    match_values_source: np.ndarray | None = None,
    model: nn.Module | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    device: str | None = None,
) -> StudentTrainer:
    """Train a source-cohort teacher with no transfer term.

    This helper intentionally reuses StudentTrainer. A teacher is just a model
    trained on source data under the chosen base objective; its predictions on
    target rows become ``teacher_score`` for the student.
    """

    teacher = StudentTrainer(base_objective=base_objective, device=device)
    teacher.fit(
        X_source,
        event_source,
        time_source,
        match_values=match_values_source,
        model=model,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
    )
    return teacher

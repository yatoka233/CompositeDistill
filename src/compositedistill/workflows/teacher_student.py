from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from torch import nn

from compositedistill.base_objectives._base import BaseObjective
from compositedistill.transfer_methods import ComponentKL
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
class EtaSelectionResult:
    """Validation results from selecting the ComponentKL distillation weight."""

    best_eta: float
    validation_metric: str
    validation_metrics: dict[float, dict[str, float]]
    best_trainer: StudentTrainer


@dataclass
class ComponentKLWorkflowResult:
    """Result of the paper-style teacher-guided ComponentKL workflow."""

    split_indices: SplitIndices
    selection: EtaSelectionResult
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


def select_component_kl_eta(
    base_objective: BaseObjective,
    X_train: np.ndarray,
    event_train: np.ndarray,
    time_train: np.ndarray,
    X_validation: np.ndarray,
    event_validation: np.ndarray,
    time_validation: np.ndarray,
    *,
    teacher_score_train: np.ndarray,
    teacher_score_validation: np.ndarray,
    match_values_train: np.ndarray | None = None,
    match_values_validation: np.ndarray | None = None,
    eta_values: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    temperature: float = 1.0,
    validation_metric: str | None = None,
    model_factory: Callable[[], nn.Module] | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    device: str | None = None,
) -> EtaSelectionResult:
    """Select ``eta`` by minimizing target validation deviance.

    For matched NCC, the default selection metric is stratified predictive
    deviance because evaluation should respect the matching structure. For
    ordinary NCC, the default is predictive deviance on the validation rows.
    """

    if not eta_values:
        raise ValueError("eta_values must contain at least one value.")
    metric_name = validation_metric or (
        "stratified_predictive_deviance"
        if match_values_validation is not None
        else "predictive_deviance"
    )

    validation_metrics: dict[float, dict[str, float]] = {}
    best_eta: float | None = None
    best_score = float("inf")
    best_trainer: StudentTrainer | None = None

    for offset, eta in enumerate(eta_values):
        eta_value = float(eta)
        # Each eta gets a fresh student. This is slower than warm-starting but
        # keeps the validation comparison easy to reason about in a paper demo.
        trainer = StudentTrainer(
            base_objective=base_objective,
            transfer_method=ComponentKL(eta=eta_value, temperature=temperature),
            device=device,
        )
        trainer.fit(
            X_train,
            event_train,
            time_train,
            teacher_score=teacher_score_train,
            match_values=match_values_train,
            model=model_factory() if model_factory is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed + offset,
        )
        metrics = trainer.evaluate(
            X_validation,
            event_validation,
            time_validation,
            strata=match_values_validation,
        )
        if metric_name not in metrics:
            raise ValueError(f"Validation metric {metric_name!r} is not available.")

        validation_metrics[eta_value] = metrics
        score = metrics[metric_name]
        if np.isfinite(score) and score < best_score:
            best_eta = eta_value
            best_score = score
            best_trainer = trainer

    if best_eta is None or best_trainer is None:
        raise RuntimeError("No finite validation score was found for eta selection.")

    return EtaSelectionResult(
        best_eta=best_eta,
        validation_metric=metric_name,
        validation_metrics=validation_metrics,
        best_trainer=best_trainer,
    )


def fit_component_kl_with_eta_selection(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    teacher_score: np.ndarray,
    match_values: np.ndarray | None = None,
    eta_values: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    temperature: float = 1.0,
    split_indices: SplitIndices | None = None,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    validation_metric: str | None = None,
    model_factory: Callable[[], nn.Module] | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    device: str | None = None,
) -> ComponentKLWorkflowResult:
    """Run target split, eta selection, final training, and test evaluation.

    The caller supplies teacher scores already evaluated on the target cohort.
    This mirrors the paper data flow: the source teacher is trained separately,
    then only its target-row scores are needed for student training.
    """

    X = np.asarray(X, dtype=np.float32)
    event = np.asarray(event)
    time = np.asarray(time)
    teacher_score = np.asarray(teacher_score, dtype=np.float32)
    if not (X.shape[0] == event.shape[0] == time.shape[0] == teacher_score.shape[0]):
        raise ValueError("X, event, time, and teacher_score must have the same row count.")
    if match_values is not None and np.asarray(match_values).shape[0] != X.shape[0]:
        raise ValueError("match_values must have the same row count as X.")

    splits = split_indices or make_train_validation_test_split(
        X.shape[0],
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    train_idx = splits.train
    val_idx = splits.validation
    test_idx = splits.test

    selection = select_component_kl_eta(
        base_objective,
        X[train_idx],
        event[train_idx],
        time[train_idx],
        X[val_idx],
        event[val_idx],
        time[val_idx],
        teacher_score_train=teacher_score[train_idx],
        teacher_score_validation=teacher_score[val_idx],
        match_values_train=_take(match_values, train_idx),
        match_values_validation=_take(match_values, val_idx),
        eta_values=eta_values,
        temperature=temperature,
        validation_metric=validation_metric,
        model_factory=model_factory,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
    )

    # After eta is selected, refit on all non-test target data before reporting
    # held-out test metrics.
    train_validation_idx = np.sort(np.concatenate([train_idx, val_idx]))
    final_trainer = StudentTrainer(
        base_objective=base_objective,
        transfer_method=ComponentKL(eta=selection.best_eta, temperature=temperature),
        device=device,
    )
    final_trainer.fit(
        X[train_validation_idx],
        event[train_validation_idx],
        time[train_validation_idx],
        teacher_score=teacher_score[train_validation_idx],
        match_values=_take(match_values, train_validation_idx),
        model=model_factory() if model_factory is not None else None,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed + 10_000,
    )
    test_metrics = final_trainer.evaluate(
        X[test_idx],
        event[test_idx],
        time[test_idx],
        strata=_take(match_values, test_idx),
    )

    return ComponentKLWorkflowResult(
        split_indices=splits,
        selection=selection,
        final_trainer=final_trainer,
        test_metrics=test_metrics,
    )


def _take(values: np.ndarray | None, indices: np.ndarray) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values)[indices]

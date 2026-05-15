from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import optuna
from sklearn.model_selection import KFold

from compositedistill.base_objectives._base import BaseObjective
from compositedistill.models import RiskMLP
from compositedistill.transfer_methods import ComponentKL
from compositedistill.workflows.student import StudentTrainer
from compositedistill.workflows.teacher_student import (
    ComponentKLFit,
    SplitIndices,
    make_train_validation_test_split,
)


@dataclass(frozen=True)
class TrainValidationSplit:
    """Row indices for a train/validation split used by teacher tuning."""

    train: np.ndarray
    validation: np.ndarray


@dataclass(frozen=True)
class NNHyperparameters:
    """Neural-network and optimizer hyperparameters selected in stage 1."""

    hidden_dim: int
    num_layers: int
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int


@dataclass(frozen=True)
class DistillationHyperparameters:
    """ComponentKL hyperparameters selected in stage 2."""

    eta: float
    temperature: float


@dataclass(frozen=True)
class NNHyperparameterSpace:
    """Optuna search space for the public RiskMLP examples."""

    hidden_dim_range: tuple[int, int] = (16, 64)
    num_layers_range: tuple[int, int] = (1, 3)
    dropout_range: tuple[float, float] = (0.0, 0.3)
    learning_rate_range: tuple[float, float] = (1e-4, 1e-2)
    weight_decay_range: tuple[float, float] = (1e-6, 1e-2)
    batch_size_choices: tuple[int, ...] = (8, 16, 32)


@dataclass(frozen=True)
class DistillationHyperparameterSpace:
    """Optuna search space for ComponentKL transfer strength and temperature."""

    eta_range: tuple[float, float] = (0.0, 20.0)
    temperature_range: tuple[float, float] = (0.1, 10.0)


@dataclass
class OptunaStageSummary:
    """Summary for one Optuna optimization stage."""

    best_value: float
    best_params: dict[str, Any]
    trials: list[dict[str, Any]]


@dataclass
class OptunaComponentKLFit(ComponentKLFit):
    """Paper-style two-stage Optuna fit artifact.

    Stage 1 selects neural-network and optimizer parameters. Stage 2 fixes those
    parameters and selects the ComponentKL transfer hyperparameters.
    """

    nn_hyperparameters: NNHyperparameters
    distillation_hyperparameters: DistillationHyperparameters
    nn_stage: OptunaStageSummary
    distillation_stage: OptunaStageSummary


@dataclass
class TargetOnlyOptunaFit:
    """Target-only student fit artifact from the stage-1 Optuna protocol."""

    split_indices: SplitIndices
    nn_hyperparameters: NNHyperparameters
    nn_stage: OptunaStageSummary
    final_trainer: StudentTrainer


@dataclass
class SourceTeacherOptunaFit:
    """Source teacher plus its stage-1 NN tuning summary."""

    split_indices: TrainValidationSplit
    nn_hyperparameters: NNHyperparameters
    nn_stage: OptunaStageSummary
    teacher: StudentTrainer


def make_train_validation_split(
    n_samples: int,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
    shuffle: bool = True,
) -> TrainValidationSplit:
    """Create deterministic train/validation indices without a test split."""

    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(indices)

    n_validation = max(1, int(round(n_samples * validation_fraction)))
    n_train = n_samples - n_validation
    if n_train < 1:
        raise ValueError("validation_fraction leaves no training rows.")

    return TrainValidationSplit(
        train=np.sort(indices[:n_train]),
        validation=np.sort(indices[n_train:]),
    )


def fit_source_teacher_with_optuna(
    base_objective: BaseObjective,
    X_source: np.ndarray,
    event_source: np.ndarray,
    time_source: np.ndarray,
    *,
    match_values_source: np.ndarray | None = None,
    validation_fraction: float = 0.2,
    n_trials: int = 10,
    n_cv_splits: int = 3,
    nn_space: NNHyperparameterSpace | None = None,
    validation_metric: str | None = None,
    epochs: int = 128,
    early_stopping_patience: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> SourceTeacherOptunaFit:
    """Tune and fit a source teacher with stage-1 NN Optuna search."""

    X_source = np.asarray(X_source, dtype=np.float32)
    event_source = np.asarray(event_source)
    time_source = np.asarray(time_source)
    if not (X_source.shape[0] == event_source.shape[0] == time_source.shape[0]):
        raise ValueError("X_source, event_source, and time_source must align.")
    if match_values_source is not None:
        match_values_source = np.asarray(match_values_source)
        if match_values_source.shape[0] != X_source.shape[0]:
            raise ValueError("match_values_source must align with X_source.")

    split = make_train_validation_split(
        X_source.shape[0],
        validation_fraction=validation_fraction,
        seed=seed,
    )
    metric_name = _metric_name(validation_metric, _take(match_values_source, split.train))
    nn_params, nn_stage = _tune_nn_hyperparameters(
        base_objective,
        X_source,
        event_source,
        time_source,
        train_indices=split.train,
        early_stop_indices=split.validation,
        match_values=match_values_source,
        teacher_score=None,
        validation_metric=metric_name,
        n_trials=n_trials,
        n_cv_splits=n_cv_splits,
        nn_space=nn_space or NNHyperparameterSpace(),
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        device=device,
    )
    teacher = StudentTrainer(base_objective=base_objective, device=device)
    teacher.fit(
        X_source[split.train],
        event_source[split.train],
        time_source[split.train],
        match_values=_take(match_values_source, split.train),
        model=_make_model(X_source.shape[1], nn_params),
        epochs=epochs,
        batch_size=nn_params.batch_size,
        learning_rate=nn_params.learning_rate,
        weight_decay=nn_params.weight_decay,
        validation_data=(
            X_source[split.validation],
            event_source[split.validation],
            time_source[split.validation],
        ),
        match_values_validation=_take(match_values_source, split.validation),
        early_stopping_patience=early_stopping_patience,
        seed=seed + 100_000,
    )

    return SourceTeacherOptunaFit(
        split_indices=split,
        nn_hyperparameters=nn_params,
        nn_stage=nn_stage,
        teacher=teacher,
    )


def fit_target_only_with_optuna_selection(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    match_values: np.ndarray | None = None,
    split_indices: SplitIndices | None = None,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    validation_metric: str | None = None,
    n_trials: int = 10,
    n_cv_splits: int = 3,
    nn_space: NNHyperparameterSpace | None = None,
    epochs: int = 128,
    early_stopping_patience: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> TargetOnlyOptunaFit:
    """Tune and fit a target-only student.

    This is the baseline analogue of ComponentKL stage 1: Optuna scores NN and
    optimizer parameters by cross-validation inside the target training split.
    The target validation split is used only for early stopping, and the test
    split is returned for an explicit final evaluation by the caller.
    """

    X = np.asarray(X, dtype=np.float32)
    event = np.asarray(event)
    time = np.asarray(time)
    if not (X.shape[0] == event.shape[0] == time.shape[0]):
        raise ValueError("X, event, and time must have the same row count.")
    if match_values is not None:
        match_values = np.asarray(match_values)
        if match_values.shape[0] != X.shape[0]:
            raise ValueError("match_values must have the same row count as X.")

    splits = split_indices or make_train_validation_test_split(
        X.shape[0],
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    metric_name = _metric_name(validation_metric, _take(match_values, splits.train))
    nn_params, nn_stage = _tune_nn_hyperparameters(
        base_objective,
        X,
        event,
        time,
        train_indices=splits.train,
        early_stop_indices=splits.validation,
        match_values=match_values,
        teacher_score=None,
        validation_metric=metric_name,
        n_trials=n_trials,
        n_cv_splits=n_cv_splits,
        nn_space=nn_space or NNHyperparameterSpace(),
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        device=device,
    )

    final_trainer = StudentTrainer(base_objective=base_objective, device=device)
    final_trainer.fit(
        X[splits.train],
        event[splits.train],
        time[splits.train],
        match_values=_take(match_values, splits.train),
        model=_make_model(X.shape[1], nn_params),
        epochs=epochs,
        batch_size=nn_params.batch_size,
        learning_rate=nn_params.learning_rate,
        weight_decay=nn_params.weight_decay,
        validation_data=(X[splits.validation], event[splits.validation], time[splits.validation]),
        match_values_validation=_take(match_values, splits.validation),
        early_stopping_patience=early_stopping_patience,
        seed=seed + 20_000,
    )
    return TargetOnlyOptunaFit(
        split_indices=splits,
        nn_hyperparameters=nn_params,
        nn_stage=nn_stage,
        final_trainer=final_trainer,
    )


def fit_component_kl_with_optuna_selection(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    teacher_score: np.ndarray,
    match_values: np.ndarray | None = None,
    split_indices: SplitIndices | None = None,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    validation_metric: str | None = None,
    nn_trials: int = 10,
    distill_trials: int = 10,
    n_cv_splits: int = 3,
    nn_space: NNHyperparameterSpace | None = None,
    distill_space: DistillationHyperparameterSpace | None = None,
    epochs: int = 128,
    early_stopping_patience: int = 5,
    seed: int = 42,
    device: str | None = None,
) -> OptunaComponentKLFit:
    """Run the paper-style two-stage Optuna tuning workflow.

    Target rows are split into train/validation/test. Optuna scores each trial
    by cross-validation inside the train split. The validation split is used only
    as the early-stopping set for trial fits and the final fit. The test split is
    returned for an explicit final evaluation by the caller.
    """

    X = np.asarray(X, dtype=np.float32)
    event = np.asarray(event)
    time = np.asarray(time)
    teacher_score = np.asarray(teacher_score, dtype=np.float32)
    if not (X.shape[0] == event.shape[0] == time.shape[0] == teacher_score.shape[0]):
        raise ValueError("X, event, time, and teacher_score must have the same row count.")
    if match_values is not None:
        match_values = np.asarray(match_values)
        if match_values.shape[0] != X.shape[0]:
            raise ValueError("match_values must have the same row count as X.")

    splits = split_indices or make_train_validation_test_split(
        X.shape[0],
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    metric_name = _metric_name(validation_metric, _take(match_values, splits.train))

    nn_params, nn_stage = _tune_nn_hyperparameters(
        base_objective,
        X,
        event,
        time,
        train_indices=splits.train,
        early_stop_indices=splits.validation,
        match_values=match_values,
        teacher_score=None,
        validation_metric=metric_name,
        n_trials=nn_trials,
        n_cv_splits=n_cv_splits,
        nn_space=nn_space or NNHyperparameterSpace(),
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        device=device,
    )
    distill_params, distill_stage = _tune_distillation_hyperparameters(
        base_objective,
        X,
        event,
        time,
        teacher_score,
        train_indices=splits.train,
        early_stop_indices=splits.validation,
        match_values=match_values,
        validation_metric=metric_name,
        nn_params=nn_params,
        n_trials=distill_trials,
        n_cv_splits=n_cv_splits,
        distill_space=distill_space or DistillationHyperparameterSpace(),
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed + 10_000,
        device=device,
    )

    final_trainer = StudentTrainer(
        base_objective=base_objective,
        transfer_method=ComponentKL(
            eta=distill_params.eta,
            temperature=distill_params.temperature,
        ),
        device=device,
    )
    final_trainer.fit(
        X[splits.train],
        event[splits.train],
        time[splits.train],
        teacher_score=teacher_score[splits.train],
        match_values=_take(match_values, splits.train),
        model=_make_model(X.shape[1], nn_params),
        epochs=epochs,
        batch_size=nn_params.batch_size,
        learning_rate=nn_params.learning_rate,
        weight_decay=nn_params.weight_decay,
        validation_data=(X[splits.validation], event[splits.validation], time[splits.validation]),
        teacher_score_validation=teacher_score[splits.validation],
        match_values_validation=_take(match_values, splits.validation),
        early_stopping_patience=early_stopping_patience,
        seed=seed + 20_000,
    )
    return OptunaComponentKLFit(
        split_indices=splits,
        final_trainer=final_trainer,
        nn_hyperparameters=nn_params,
        distillation_hyperparameters=distill_params,
        nn_stage=nn_stage,
        distillation_stage=distill_stage,
    )


def evaluate_fit_on_split(
    fit: ComponentKLFit | TargetOnlyOptunaFit,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    split: str = "test",
    match_values: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a fitted workflow artifact on one stored target split.

    The Optuna fit helpers intentionally do not evaluate the held-out test set.
    Call this function after model selection when you are ready to report final
    metrics.
    """

    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be one of: train, validation, test.")

    X = np.asarray(X, dtype=np.float32)
    event = np.asarray(event)
    time = np.asarray(time)
    if not (X.shape[0] == event.shape[0] == time.shape[0]):
        raise ValueError("X, event, and time must have the same row count.")
    if match_values is not None:
        match_values = np.asarray(match_values)
        if match_values.shape[0] != X.shape[0]:
            raise ValueError("match_values must have the same row count as X.")

    indices = getattr(fit.split_indices, split)
    return fit.final_trainer.evaluate(
        X[indices],
        event[indices],
        time[indices],
        strata=_take(match_values, indices),
    )


def _tune_nn_hyperparameters(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    train_indices: np.ndarray,
    early_stop_indices: np.ndarray,
    match_values: np.ndarray | None,
    teacher_score: np.ndarray | None,
    validation_metric: str,
    n_trials: int,
    n_cv_splits: int,
    nn_space: NNHyperparameterSpace,
    epochs: int,
    early_stopping_patience: int,
    seed: int,
    device: str | None,
) -> tuple[NNHyperparameters, OptunaStageSummary]:
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    cv = _make_cv(train_indices, n_cv_splits, seed)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_nn_params(trial, nn_space)
        return _cross_validated_score(
            base_objective,
            X,
            event,
            time,
            train_indices=train_indices,
            early_stop_indices=early_stop_indices,
            cv=cv,
            match_values=match_values,
            teacher_score=teacher_score,
            transfer_method=None,
            nn_params=params,
            validation_metric=validation_metric,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
            device=device,
        )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = _nn_params_from_dict(study.best_params)
    return best_params, _stage_summary(study)


def _tune_distillation_hyperparameters(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    teacher_score: np.ndarray,
    *,
    train_indices: np.ndarray,
    early_stop_indices: np.ndarray,
    match_values: np.ndarray | None,
    validation_metric: str,
    nn_params: NNHyperparameters,
    n_trials: int,
    n_cv_splits: int,
    distill_space: DistillationHyperparameterSpace,
    epochs: int,
    early_stopping_patience: int,
    seed: int,
    device: str | None,
) -> tuple[DistillationHyperparameters, OptunaStageSummary]:
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    cv = _make_cv(train_indices, n_cv_splits, seed)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_distillation_params(trial, distill_space)
        return _cross_validated_score(
            base_objective,
            X,
            event,
            time,
            train_indices=train_indices,
            early_stop_indices=early_stop_indices,
            cv=cv,
            match_values=match_values,
            teacher_score=teacher_score,
            transfer_method=ComponentKL(
                eta=params.eta,
                temperature=params.temperature,
            ),
            nn_params=nn_params,
            validation_metric=validation_metric,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
            device=device,
        )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = DistillationHyperparameters(
        eta=float(study.best_params["eta"]),
        temperature=float(study.best_params["temperature"]),
    )
    return best_params, _stage_summary(study)


def _cross_validated_score(
    base_objective: BaseObjective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    train_indices: np.ndarray,
    early_stop_indices: np.ndarray,
    cv: KFold,
    match_values: np.ndarray | None,
    teacher_score: np.ndarray | None,
    transfer_method: ComponentKL | None,
    nn_params: NNHyperparameters,
    validation_metric: str,
    epochs: int,
    early_stopping_patience: int,
    seed: int,
    device: str | None,
) -> float:
    fold_scores: list[float] = []
    for fold, (fit_pos, score_pos) in enumerate(cv.split(train_indices)):
        fit_idx = train_indices[fit_pos]
        score_idx = train_indices[score_pos]
        trainer = StudentTrainer(
            base_objective=base_objective,
            transfer_method=transfer_method,
            device=device,
        )
        try:
            trainer.fit(
                X[fit_idx],
                event[fit_idx],
                time[fit_idx],
                teacher_score=_take(teacher_score, fit_idx),
                match_values=_take(match_values, fit_idx),
                model=_make_model(X.shape[1], nn_params),
                epochs=epochs,
                batch_size=nn_params.batch_size,
                learning_rate=nn_params.learning_rate,
                weight_decay=nn_params.weight_decay,
                validation_data=(
                    X[early_stop_indices],
                    event[early_stop_indices],
                    time[early_stop_indices],
                ),
                teacher_score_validation=_take(teacher_score, early_stop_indices),
                match_values_validation=_take(match_values, early_stop_indices),
                early_stopping_patience=early_stopping_patience,
                seed=seed + fold,
            )
            metrics = trainer.evaluate(
                X[score_idx],
                event[score_idx],
                time[score_idx],
                strata=_take(match_values, score_idx),
            )
            score = float(metrics[validation_metric])
        except Exception:
            return float("inf")
        if not np.isfinite(score):
            return float("inf")
        fold_scores.append(score)

    return float(np.mean(fold_scores)) if fold_scores else float("inf")


def _suggest_nn_params(
    trial: optuna.Trial,
    space: NNHyperparameterSpace,
) -> NNHyperparameters:
    return NNHyperparameters(
        hidden_dim=trial.suggest_int(
            "hidden_dim",
            space.hidden_dim_range[0],
            space.hidden_dim_range[1],
            log=True,
        ),
        num_layers=trial.suggest_int(
            "num_layers",
            space.num_layers_range[0],
            space.num_layers_range[1],
        ),
        dropout=trial.suggest_float(
            "dropout",
            space.dropout_range[0],
            space.dropout_range[1],
        ),
        learning_rate=trial.suggest_float(
            "learning_rate",
            space.learning_rate_range[0],
            space.learning_rate_range[1],
            log=True,
        ),
        weight_decay=trial.suggest_float(
            "weight_decay",
            space.weight_decay_range[0],
            space.weight_decay_range[1],
            log=True,
        ),
        batch_size=int(trial.suggest_categorical("batch_size", list(space.batch_size_choices))),
    )


def _suggest_distillation_params(
    trial: optuna.Trial,
    space: DistillationHyperparameterSpace,
) -> DistillationHyperparameters:
    return DistillationHyperparameters(
        eta=trial.suggest_float("eta", space.eta_range[0], space.eta_range[1]),
        temperature=trial.suggest_float(
            "temperature",
            space.temperature_range[0],
            space.temperature_range[1],
            log=True,
        ),
    )


def _nn_params_from_dict(params: dict[str, Any]) -> NNHyperparameters:
    return NNHyperparameters(
        hidden_dim=int(params["hidden_dim"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        batch_size=int(params["batch_size"]),
    )


def _make_model(input_dim: int, params: NNHyperparameters) -> RiskMLP:
    return RiskMLP(
        input_dim=input_dim,
        hidden_dim=params.hidden_dim,
        num_layers=params.num_layers,
        dropout=params.dropout,
    )


def _make_cv(train_indices: np.ndarray, n_cv_splits: int, seed: int) -> KFold:
    n_splits = min(int(n_cv_splits), len(train_indices))
    if n_splits < 2:
        raise ValueError("At least two training rows are required for CV tuning.")
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _metric_name(validation_metric: str | None, match_values: np.ndarray | None) -> str:
    return validation_metric or (
        "stratified_predictive_deviance"
        if match_values is not None
        else "predictive_deviance"
    )


def _take(values: np.ndarray | None, indices: np.ndarray) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values)[indices]


def _stage_summary(study: optuna.Study) -> OptunaStageSummary:
    return OptunaStageSummary(
        best_value=float(study.best_value),
        best_params=dict(study.best_params),
        trials=[
            {
                "number": trial.number,
                "value": None if trial.value is None else float(trial.value),
                "params": dict(trial.params),
                "state": trial.state.name,
            }
            for trial in study.trials
        ],
    )


def optuna_fit_to_dict(
    fit: OptunaComponentKLFit | TargetOnlyOptunaFit,
) -> dict[str, Any]:
    """Return a JSON-serializable fit summary for CLI output."""

    payload = {
        "split_indices": {
            "train": fit.split_indices.train.tolist(),
            "validation": fit.split_indices.validation.tolist(),
            "test": fit.split_indices.test.tolist(),
        },
        "nn_hyperparameters": asdict(fit.nn_hyperparameters),
        "nn_stage": asdict(fit.nn_stage),
    }
    if isinstance(fit, OptunaComponentKLFit):
        payload["distillation_hyperparameters"] = asdict(fit.distillation_hyperparameters)
        payload["distillation_stage"] = asdict(fit.distillation_stage)
    return payload

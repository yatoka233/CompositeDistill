import numpy as np

from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation import simulate_ncc_survival_data, simulated_teacher_risk_score
from compositedistill.workflows import (
    DistillationHyperparameterSpace,
    NNHyperparameterSpace,
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
    fit_target_only_with_optuna_selection,
)


def test_component_kl_two_stage_optuna_workflow_runs_for_ncc():
    data = simulate_ncc_survival_data(240, seed=2026)
    feature_columns = [column for column in data.columns if column.startswith("X")]
    fit_data, test_data = _fit_test_frames(data, n_fit=192, seed=2026)
    X_fit = fit_data[feature_columns].to_numpy()
    X_test = test_data[feature_columns].to_numpy()
    teacher_score = simulated_teacher_risk_score(X_fit)

    student_fit = fit_component_kl_with_optuna_selection(
        NCCObjective(n_controls=2),
        X_fit,
        fit_data["event"].to_numpy(),
        fit_data["duration"].to_numpy(),
        teacher_score=teacher_score,
        nn_trials=1,
        distill_trials=1,
        n_cv_splits=2,
        nn_space=NNHyperparameterSpace(
            hidden_dim_range=(8, 16),
            num_layers_range=(1, 1),
            dropout_range=(0.0, 0.1),
            learning_rate_range=(1e-4, 1e-3),
            weight_decay_range=(1e-6, 1e-5),
            batch_size_choices=(4,),
        ),
        distill_space=DistillationHyperparameterSpace(
            eta_range=(0.0, 1.0),
            temperature_range=(0.5, 2.0),
        ),
        epochs=1,
        early_stopping_patience=1,
        seed=2026,
        device="cpu",
    )

    assert student_fit.nn_stage.trials
    assert student_fit.distillation_stage.trials
    assert 0.0 <= student_fit.distillation_hyperparameters.eta <= 1.0
    assert 0.5 <= student_fit.distillation_hyperparameters.temperature <= 2.0
    assert not hasattr(student_fit, "test_metrics")
    assert not hasattr(student_fit.split_indices, "test")
    metrics = evaluate_fit(
        student_fit,
        X_test,
        test_data["event"].to_numpy(),
        test_data["duration"].to_numpy(),
    )
    assert "predictive_deviance" in metrics


def test_target_only_optuna_workflow_runs_for_ncc_without_teacher():
    data = simulate_ncc_survival_data(240, seed=2030)
    feature_columns = [column for column in data.columns if column.startswith("X")]
    fit_data, test_data = _fit_test_frames(data, n_fit=192, seed=2030)
    X_fit = fit_data[feature_columns].to_numpy()
    X_test = test_data[feature_columns].to_numpy()

    student_fit = fit_target_only_with_optuna_selection(
        NCCObjective(n_controls=2),
        X_fit,
        fit_data["event"].to_numpy(),
        fit_data["duration"].to_numpy(),
        n_trials=1,
        n_cv_splits=2,
        nn_space=NNHyperparameterSpace(
            hidden_dim_range=(8, 16),
            num_layers_range=(1, 1),
            dropout_range=(0.0, 0.1),
            learning_rate_range=(1e-4, 1e-3),
            weight_decay_range=(1e-6, 1e-5),
            batch_size_choices=(4,),
        ),
        epochs=1,
        early_stopping_patience=1,
        seed=2030,
        device="cpu",
    )

    assert student_fit.nn_stage.trials
    assert student_fit.final_trainer.transfer_method is None
    assert not hasattr(student_fit, "test_metrics")
    assert not hasattr(student_fit.split_indices, "test")
    metrics = evaluate_fit(
        student_fit,
        X_test,
        test_data["event"].to_numpy(),
        test_data["duration"].to_numpy(),
    )
    assert "predictive_deviance" in metrics


def _fit_test_frames(data, *, n_fit: int, seed: int):
    indices = np.random.default_rng(seed).permutation(len(data))
    fit_idx = indices[:n_fit]
    test_idx = indices[n_fit:]
    return (
        data.iloc[fit_idx].reset_index(drop=True),
        data.iloc[test_idx].reset_index(drop=True),
    )

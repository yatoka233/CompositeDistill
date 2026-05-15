from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation import simulate_ncc_survival_data, simulated_teacher_risk_score
from compositedistill.workflows import (
    DistillationHyperparameterSpace,
    NNHyperparameterSpace,
    fit_component_kl_with_optuna_selection,
    fit_target_only_with_optuna_selection,
)


def test_component_kl_two_stage_optuna_workflow_runs_for_ncc():
    data = simulate_ncc_survival_data(96, seed=2026)
    feature_columns = [column for column in data.columns if column.startswith("X")]
    X = data[feature_columns].to_numpy()
    teacher_score = simulated_teacher_risk_score(X)

    result = fit_component_kl_with_optuna_selection(
        NCCObjective(n_controls=2),
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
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

    assert result.nn_stage.trials
    assert result.distillation_stage.trials
    assert 0.0 <= result.distillation_hyperparameters.eta <= 1.0
    assert 0.5 <= result.distillation_hyperparameters.temperature <= 2.0
    assert "predictive_deviance" in result.test_metrics


def test_target_only_optuna_workflow_runs_for_ncc_without_teacher():
    data = simulate_ncc_survival_data(96, seed=2030)
    feature_columns = [column for column in data.columns if column.startswith("X")]
    X = data[feature_columns].to_numpy()

    result = fit_target_only_with_optuna_selection(
        NCCObjective(n_controls=2),
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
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

    assert result.nn_stage.trials
    assert result.final_trainer.transfer_method is None
    assert "predictive_deviance" in result.test_metrics

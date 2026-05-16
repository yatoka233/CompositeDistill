"""Use precomputed teacher scores with ComponentKL.

This example represents the bring-your-own-teacher workflow. The teacher risk
score is already available as one column aligned to the target table. The same
pattern applies when scores are read from a CSV or produced by an external
model: split or merge the table first, then pass the score array whose rows
match the feature matrix used for fitting.
"""

from compositedistill import (
    ComponentKL,
    DistillationHyperparameterSpace,
    NCCObjective,
    NNHyperparameterSpace,
    RiskMLP,
    StudentTrainer,
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
)
from compositedistill.simulation import simulate_ncc_survival_data, simulated_teacher_risk_score


def main() -> None:
    data = simulate_ncc_survival_data(260, seed=2027)
    feature_columns = [column for column in data.columns if column.startswith("X")]
    data["teacher_score"] = simulated_teacher_risk_score(data[feature_columns].to_numpy())

    target_fit = data.iloc[:200].reset_index(drop=True)
    target_test = data.iloc[200:].reset_index(drop=True)
    X_fit = target_fit[feature_columns].to_numpy()
    event_fit = target_fit["event"].to_numpy()
    time_fit = target_fit["duration"].to_numpy()
    teacher_score_fit = target_fit["teacher_score"].to_numpy()
    X_test = target_test[feature_columns].to_numpy()
    event_test = target_test["event"].to_numpy()
    time_test = target_test["duration"].to_numpy()

    fixed_trainer = StudentTrainer(
        base_objective=NCCObjective(n_controls=6),
        transfer_method=ComponentKL(eta=2.0, temperature=1.0),
        device="cpu",
    )
    fixed_trainer.fit(
        X_fit,
        event_fit,
        time_fit,
        teacher_score=teacher_score_fit,
        model=RiskMLP(input_dim=X_fit.shape[1], hidden_dim=32, num_layers=2, dropout=0.1),
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        seed=2027,
    )
    fixed_metrics = fixed_trainer.evaluate(X_test, event_test, time_test)

    optuna_fit = fit_component_kl_with_optuna_selection(
        NCCObjective(n_controls=6),
        X_fit,
        event_fit,
        time_fit,
        teacher_score=teacher_score_fit,
        nn_space=NNHyperparameterSpace(
            hidden_dim_range=(16, 32),
            num_layers_range=(1, 2),
            dropout_range=(0.0, 0.1),
            learning_rate_range=(1e-4, 1e-3),
            weight_decay_range=(1e-6, 1e-4),
            batch_size_choices=(8, 16),
        ),
        distill_space=DistillationHyperparameterSpace(
            eta_range=(0.0, 4.0),
            temperature_range=(0.5, 2.0),
        ),
        nn_trials=1,
        distill_trials=1,
        n_cv_splits=2,
        epochs=1,
        early_stopping_patience=1,
        seed=2027,
        device="cpu",
    )
    optuna_metrics = evaluate_fit(optuna_fit, X_test, event_test, time_test)

    print(
        "Fixed ComponentKL: "
        f"C-index={fixed_metrics['c_index']:.4f}, "
        f"predictive deviance={fixed_metrics['predictive_deviance']:.4f}"
    )
    print(
        "Optuna ComponentKL: "
        f"eta={optuna_fit.distillation_hyperparameters.eta:.4f}, "
        f"temperature={optuna_fit.distillation_hyperparameters.temperature:.4f}, "
        f"C-index={optuna_metrics['c_index']:.4f}"
    )


if __name__ == "__main__":
    main()

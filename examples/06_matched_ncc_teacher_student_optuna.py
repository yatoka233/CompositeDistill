"""Matched NCC teacher-student workflow with two-stage Optuna tuning.

This compact example simulates separate source and target cohorts, tunes and
trains a source teacher, evaluates that teacher on target rows, then uses the
paper-style two-stage Optuna flow to tune the target student.
"""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.simulation import simulate_matched_ncc_survival_data
from compositedistill.workflows import (
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher_with_optuna,
)


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    feature_columns = [f"X{i + 1}" for i in range(12)]

    source = simulate_matched_ncc_survival_data(360, seed=2024)
    target = simulate_matched_ncc_survival_data(300, seed=2026)

    objective = MatchedNCCObjective(n_controls=6, match_columns=match_columns)
    # The source teacher is tuned on source training folds and uses source
    # validation rows only for early stopping.
    teacher_fit = fit_source_teacher_with_optuna(
        objective,
        source[feature_columns].to_numpy(),
        source["event"].to_numpy(),
        source["duration"].to_numpy(),
        match_values_source=source[match_columns].to_numpy(),
        n_trials=1,
        n_cv_splits=2,
        epochs=1,
        early_stopping_patience=1,
        seed=2024,
    )

    # Keep the test cohort outside the fit helper. The helper will only split
    # target_fit into train/validation for tuning and early stopping.
    target_fit = target.iloc[:240].reset_index(drop=True)
    target_test = target.iloc[240:].reset_index(drop=True)
    target_fit_X = target_fit[feature_columns].to_numpy()
    target_fit_event = target_fit["event"].to_numpy()
    target_fit_time = target_fit["duration"].to_numpy()
    target_fit_match = target_fit[match_columns].to_numpy()
    target_test_X = target_test[feature_columns].to_numpy()
    target_test_event = target_test["event"].to_numpy()
    target_test_time = target_test["duration"].to_numpy()
    target_test_match = target_test[match_columns].to_numpy()
    teacher_score = teacher_fit.teacher.predict_risk(target_fit_X)
    # Stage 1 tunes NN/optimizer parameters by target-train CV. Stage 2 fixes
    # those NN parameters and tunes ComponentKL eta and temperature.
    student_fit = fit_component_kl_with_optuna_selection(
        objective,
        target_fit_X,
        target_fit_event,
        target_fit_time,
        teacher_score=teacher_score,
        match_values=target_fit_match,
        nn_trials=1,
        distill_trials=1,
        n_cv_splits=2,
        epochs=1,
        early_stopping_patience=1,
        seed=2026,
    )
    test_metrics = evaluate_fit(
        student_fit,
        target_test_X,
        target_test_event,
        target_test_time,
        match_values=target_test_match,
    )

    print(f"Selected NN params: {student_fit.nn_hyperparameters}")
    print(f"Selected distillation params: {student_fit.distillation_hyperparameters}")
    print(
        "Held-out test: "
        f"C-index={test_metrics['c_index']:.4f}, "
        f"stratified C-index={test_metrics['stratified_c_index']:.4f}, "
        f"stratified predictive deviance="
        f"{test_metrics['stratified_predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

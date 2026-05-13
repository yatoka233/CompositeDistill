"""Matched NCC teacher-student workflow with validation-based eta selection.

This is the most complete public example. It simulates separate source and
target cohorts, trains a source teacher, evaluates that teacher on target rows,
selects the ComponentKL weight eta on target validation data, refits the final
student, and reports held-out test metrics.
"""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.simulation import simulate_matched_ncc_survival_data
from compositedistill.workflows import (
    fit_component_kl_with_eta_selection,
    fit_source_teacher,
)


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    feature_columns = [f"X{i + 1}" for i in range(12)]

    source = simulate_matched_ncc_survival_data(360, seed=2024)
    target = simulate_matched_ncc_survival_data(300, seed=2026)

    objective = MatchedNCCObjective(n_controls=6, match_columns=match_columns)
    # The teacher is trained only on the source cohort. After this step, the
    # target workflow needs only the teacher's target-row risk scores.
    teacher = fit_source_teacher(
        objective,
        source[feature_columns].to_numpy(),
        source["event"].to_numpy(),
        source["duration"].to_numpy(),
        match_values_source=source[match_columns].to_numpy(),
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        seed=2024,
    )

    target_X = target[feature_columns].to_numpy()
    teacher_score = teacher.predict_risk(target_X)
    # This helper performs target train/validation/test splitting, eta sweep,
    # final train+validation refit, and held-out test evaluation.
    result = fit_component_kl_with_eta_selection(
        objective,
        target_X,
        target["event"].to_numpy(),
        target["duration"].to_numpy(),
        teacher_score=teacher_score,
        match_values=target[match_columns].to_numpy(),
        eta_values=(0.0, 0.5, 1.0, 2.0),
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        seed=2026,
    )

    print(
        "Selected eta="
        f"{result.selection.best_eta:.2f} by {result.selection.validation_metric}"
    )
    for eta, metrics in result.selection.validation_metrics.items():
        print(
            f"eta={eta:.2f}: "
            f"validation stratified predictive deviance="
            f"{metrics['stratified_predictive_deviance']:.4f}"
        )
    print(
        "Held-out test: "
        f"C-index={result.test_metrics['c_index']:.4f}, "
        f"stratified C-index={result.test_metrics['stratified_c_index']:.4f}, "
        f"stratified predictive deviance="
        f"{result.test_metrics['stratified_predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

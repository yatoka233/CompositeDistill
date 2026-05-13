"""Matched NCC transfer-method comparison smoke example."""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.models import RiskMLP
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
)
from compositedistill.transfer_methods import ComponentKL, FineTune, MSEDistill
from compositedistill.workflows import StudentTrainer


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    data = simulate_matched_ncc_survival_data(400, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    student_feature_columns = feature_columns[:8]
    teacher_X = data[feature_columns].to_numpy()
    student_X = data[student_feature_columns].to_numpy()
    event = data["event"].to_numpy()
    time = data["duration"].to_numpy()
    match_values = data[match_columns].to_numpy()

    objective = MatchedNCCObjective(n_controls=8, match_columns=match_columns)
    teacher_trainer = StudentTrainer(base_objective=objective)
    teacher_trainer.fit(
        teacher_X,
        event,
        time,
        match_values=match_values,
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        seed=2025,
    )
    teacher_model = teacher_trainer.model
    teacher_score = teacher_trainer.predict_risk(teacher_X)

    methods = [
        ("target_only", None),
        ("component_kl", ComponentKL(eta=2.0)),
        ("mse_distill", MSEDistill(eta=2.0)),
        ("fine_tune", FineTune()),
    ]

    for method_name, method in methods:
        trainer = StudentTrainer(base_objective=objective, transfer_method=method)
        model = RiskMLP(input_dim=student_X.shape[1]) if isinstance(method, FineTune) else None
        history = trainer.fit(
            student_X,
            event,
            time,
            teacher_score=teacher_score if isinstance(method, (ComponentKL, MSEDistill)) else None,
            teacher_model=teacher_model if isinstance(method, FineTune) else None,
            match_values=match_values,
            model=model,
            epochs=1,
            batch_size=16,
            learning_rate=1e-3,
            seed=2026,
        )
        metrics = trainer.evaluate(student_X, event, time, strata=match_values)
        print(
            f"{method_name}: "
            f"loss={history['loss'][-1]:.4f}, "
            f"C-index={metrics['c_index']:.4f}, "
            f"stratified predictive deviance="
            f"{metrics['stratified_predictive_deviance']:.4f}"
        )


if __name__ == "__main__":
    main()

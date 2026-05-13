"""Matched NCC component-wise KL distillation smoke example.

This is the matched version of the proposed method. Each component is a matched
case-control set, and the ComponentKL term aligns teacher and student local
distributions inside that matched set. This is the closest single-file example
to the paper's matched NCC objective, without source-teacher training.
"""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulated_teacher_risk_score,
)
from compositedistill.transfer_methods import ComponentKL
from compositedistill.workflows import StudentTrainer


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    data = simulate_matched_ncc_survival_data(400, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    X = data[feature_columns].to_numpy()
    # One teacher risk score per target row. The trainer will index these scores
    # into each matched comparability set during loss computation.
    teacher_score = simulated_teacher_risk_score(X)

    trainer = StudentTrainer(
        base_objective=MatchedNCCObjective(n_controls=8, match_columns=match_columns),
        transfer_method=ComponentKL(eta=2.0),
    )
    history = trainer.fit(
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
        match_values=data[match_columns].to_numpy(),
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        seed=2026,
        verbose=True,
    )
    metrics = trainer.evaluate(
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        strata=data[match_columns].to_numpy(),
    )

    print(f"Finished matched NCC component KL smoke train. Final loss: {history['loss'][-1]:.4f}")
    print(
        "Evaluation: "
        f"C-index={metrics['c_index']:.4f}, "
        f"stratified C-index={metrics['stratified_c_index']:.4f}, "
        f"predictive deviance={metrics['predictive_deviance']:.4f}, "
        f"stratified predictive deviance={metrics['stratified_predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

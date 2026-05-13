"""NCC component-wise KL distillation smoke example."""

from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation import (
    simulate_ncc_survival_data,
    simulated_teacher_risk_score,
)
from compositedistill.transfer_methods import ComponentKL
from compositedistill.workflows import StudentTrainer


def main() -> None:
    data = simulate_ncc_survival_data(300, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    X = data[feature_columns].to_numpy()
    teacher_score = simulated_teacher_risk_score(X)

    trainer = StudentTrainer(
        base_objective=NCCObjective(n_controls=8),
        transfer_method=ComponentKL(eta=2.0),
    )
    history = trainer.fit(
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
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
    )

    print(f"Finished NCC component KL smoke train. Final loss: {history['loss'][-1]:.4f}")
    print(
        "Evaluation: "
        f"C-index={metrics['c_index']:.4f}, "
        f"predictive deviance={metrics['predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

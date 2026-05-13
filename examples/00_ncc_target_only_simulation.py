"""Target-only NCC training smoke example.

This is the minimal no-teacher baseline for the paper setting. It simulates a
target cohort, builds sampled nested case-control comparability sets around
observed failures, and trains the student with only the target NCC objective.
Use this example to see the base objective before any distillation is added.
"""

from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.workflows import StudentTrainer


def main() -> None:
    data = simulate_ncc_survival_data(300, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]

    # NCCObjective samples up to eight controls from each case's risk set.
    # transfer_method=None means eta is effectively zero: no teacher guidance.
    trainer = StudentTrainer(base_objective=NCCObjective(n_controls=8), transfer_method=None)
    history = trainer.fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        seed=2026,
        verbose=True,
    )

    print(f"Finished target-only NCC smoke train. Final loss: {history['loss'][-1]:.4f}")


if __name__ == "__main__":
    main()

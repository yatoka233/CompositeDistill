"""Target-only NCC training smoke example."""

from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.workflows import StudentTrainer


def main() -> None:
    data = simulate_ncc_survival_data(300, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]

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

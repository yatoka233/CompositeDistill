from compositedistill.base_objectives import NCCObjective
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.workflows import StudentTrainer


def test_target_only_ncc_smoke_train():
    data = simulate_ncc_survival_data(120, seed=7)
    feature_columns = [c for c in data.columns if c.startswith("X")]

    trainer = StudentTrainer(base_objective=NCCObjective(n_controls=4), transfer_method=None, device="cpu")
    history = trainer.fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        epochs=2,
        batch_size=4,
        learning_rate=1e-3,
        seed=7,
    )

    assert len(history["loss"]) == 2
    assert all(loss >= 0 for loss in history["loss"])


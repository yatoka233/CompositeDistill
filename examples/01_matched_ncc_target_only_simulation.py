"""Target-only matched NCC training smoke example."""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.simulation.matched_ncc_data import simulate_matched_ncc_survival_data
from compositedistill.workflows import StudentTrainer


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    data = simulate_matched_ncc_survival_data(400, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]

    trainer = StudentTrainer(
        base_objective=MatchedNCCObjective(n_controls=8, match_columns=match_columns),
        transfer_method=None,
    )
    history = trainer.fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        match_values=data[match_columns].to_numpy(),
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        seed=2026,
        verbose=True,
    )
    metrics = trainer.evaluate(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        strata=data[match_columns].to_numpy(),
    )

    print(f"Finished target-only matched NCC smoke train. Final loss: {history['loss'][-1]:.4f}")
    print(
        "Evaluation: "
        f"C-index={metrics['c_index']:.4f}, "
        f"stratified C-index={metrics['stratified_c_index']:.4f}, "
        f"predictive deviance={metrics['predictive_deviance']:.4f}, "
        f"stratified predictive deviance={metrics['stratified_predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

"""Target-only matched NCC training smoke example.

This extends the NCC baseline by requiring controls to match each case on the
simulated matching variables. It mirrors the paper's matched NCC setting but
does not use teacher information. The printed metrics include stratified
versions because matched evaluation should respect the matching structure.
"""

from compositedistill.base_objectives import MatchedNCCObjective
from compositedistill.simulation.matched_ncc_data import simulate_matched_ncc_survival_data
from compositedistill.workflows import StudentTrainer


def main() -> None:
    match_columns = ["match_age_group", "match_binary"]
    data = simulate_matched_ncc_survival_data(400, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]

    # MatchedNCCObjective builds each component from a case and controls that
    # are both at risk and in the same exact matching stratum.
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
        # Passing the same matching matrix activates stratified metrics.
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

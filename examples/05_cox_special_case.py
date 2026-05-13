"""Cox / DeepSurv special-case distillation smoke example.

The paper's component view includes the ordinary Cox partial likelihood as the
full-risk-set special case. This example is included for orientation and
comparison: it uses a Cox base objective and CoxKL transfer instead of sampled
NCC or matched NCC components.
"""

from compositedistill.base_objectives import CoxObjective
from compositedistill.simulation import simulate_ncc_survival_data, simulated_teacher_risk_score
from compositedistill.transfer_methods import CoxKL
from compositedistill.workflows import StudentTrainer


def main() -> None:
    data = simulate_ncc_survival_data(300, seed=2026)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    X = data[feature_columns].to_numpy()
    teacher_score = simulated_teacher_risk_score(X)

    # CoxObjective uses the full sorted risk-set representation rather than
    # sampled case-control strata.
    trainer = StudentTrainer(base_objective=CoxObjective(), transfer_method=CoxKL(eta=1.0))
    history = trainer.fit(
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
        epochs=2,
        learning_rate=1e-3,
        seed=2026,
        verbose=True,
    )
    metrics = trainer.evaluate(
        X,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
    )

    print(f"Finished CoxKL special-case smoke train. Final loss: {history['loss'][-1]:.4f}")
    print(
        "Evaluation: "
        f"C-index={metrics['c_index']:.4f}, "
        f"predictive deviance={metrics['predictive_deviance']:.4f}"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import numpy as np
import torch

from compositedistill import (
    ComponentKL,
    CoxKL,
    FineTune,
    MatchedNCCObjective,
    MSEDistill,
    NCCObjective,
    RiskMLP,
    StudentTrainer,
)
from compositedistill.base_objectives import CoxObjective
from compositedistill.base_objectives.losses import component_partial_likelihood_loss
from compositedistill.evaluation import (
    concordance_index,
    stratified_concordance_index,
    stratified_predictive_deviance,
)
from compositedistill.sampling import sample_matched_ncc_strata, sample_ncc_strata
from compositedistill.simulation.matched_ncc_data import simulate_matched_ncc_survival_data
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.simulation.teacher_scores import simulated_teacher_risk_score


def main() -> None:
    assert StudentTrainer(NCCObjective(n_controls=2)).is_distilled is False
    assert RiskMLP(input_dim=3)

    event = np.array([1, 0, 1, 0, 0])
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert len(sample_ncc_strata(event, time, 2, seed=1)) == 2

    match_values = np.array([[0], [0], [1], [1], [1]])
    _ = sample_matched_ncc_strata(event, time, match_values, 2, seed=1)
    assert concordance_index(event, time, np.array([3.0, 2.0, 1.0, 0.0, -1.0])) == 1.0
    toy_risk = np.array([3.0, 2.0, 1.0, 0.0, -1.0])
    assert stratified_concordance_index(event, time, toy_risk, match_values) >= 0.0
    assert stratified_predictive_deviance(event, time, toy_risk, match_values) >= 0.0

    log_risk = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
    loss = component_partial_likelihood_loss(
        log_risk,
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([1.0, 0.0, 0.0]),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert log_risk.grad is not None

    StudentTrainer(CoxObjective(), CoxKL(eta=1.0))
    try:
        StudentTrainer(MatchedNCCObjective(n_controls=2, match_columns=["m"]), CoxKL(eta=1.0))
    except ValueError:
        pass
    else:
        raise AssertionError("CoxKL should require a Cox-compatible base objective.")

    data = simulate_ncc_survival_data(80, seed=7)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    teacher_score = simulated_teacher_risk_score(data[feature_columns].to_numpy())
    history = StudentTrainer(NCCObjective(n_controls=3), device="cpu").fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        epochs=1,
        batch_size=4,
        seed=7,
    )
    assert len(history["loss"]) == 1
    assert history["loss"][0] >= 0

    component_history = StudentTrainer(
        NCCObjective(n_controls=3),
        ComponentKL(eta=1.0),
        device="cpu",
    ).fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
        epochs=1,
        batch_size=4,
        seed=7,
    )
    assert len(component_history["loss"]) == 1
    assert component_history["loss"][0] >= 0

    mse_history = StudentTrainer(
        NCCObjective(n_controls=3),
        MSEDistill(eta=1.0),
        device="cpu",
    ).fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
        epochs=1,
        batch_size=4,
        seed=7,
    )
    assert len(mse_history["loss"]) == 1
    assert mse_history["loss"][0] >= 0

    cox_history = StudentTrainer(CoxObjective(), CoxKL(eta=1.0), device="cpu").fit(
        data[feature_columns].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_score=teacher_score,
        epochs=1,
        seed=7,
    )
    assert len(cox_history["loss"]) == 1
    assert cox_history["loss"][0] >= 0

    teacher_model = RiskMLP(
        input_dim=len(feature_columns),
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    student_model = RiskMLP(input_dim=8, hidden_dim=16, num_layers=2, dropout=0.0)
    finetune_trainer = StudentTrainer(NCCObjective(n_controls=3), FineTune(), device="cpu")
    finetune_history = finetune_trainer.fit(
        data[feature_columns[:8]].to_numpy(),
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_model=teacher_model,
        model=student_model,
        epochs=1,
        batch_size=4,
        learning_rate=0.0,
        seed=7,
    )
    assert len(finetune_history["loss"]) == 1
    assert "network.0.weight" not in finetune_trainer.transferred_parameters_
    assert finetune_trainer.transferred_parameters_

    matched_data = simulate_matched_ncc_survival_data(120, seed=8)
    match_columns = ["match_age_group", "match_binary"]
    matched_features = [c for c in matched_data.columns if c.startswith("X")]
    matched_trainer = StudentTrainer(
        MatchedNCCObjective(n_controls=3, match_columns=match_columns),
        device="cpu",
    )
    matched_history = matched_trainer.fit(
        matched_data[matched_features].to_numpy(),
        matched_data["event"].to_numpy(),
        matched_data["duration"].to_numpy(),
        match_values=matched_data[match_columns].to_numpy(),
        epochs=1,
        batch_size=4,
        seed=8,
    )
    matched_metrics = matched_trainer.evaluate(
        matched_data[matched_features].to_numpy(),
        matched_data["event"].to_numpy(),
        matched_data["duration"].to_numpy(),
        strata=matched_data[match_columns].to_numpy(),
    )
    assert len(matched_history["loss"]) == 1
    assert matched_metrics["predictive_deviance"] >= 0
    assert matched_metrics["stratified_predictive_deviance"] >= 0
    print("manual smoke assertions passed")


if __name__ == "__main__":
    main()

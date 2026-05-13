import pytest
import torch

from compositedistill.base_objectives import CoxObjective, MatchedNCCObjective, NCCObjective
from compositedistill.models import RiskMLP
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.transfer_methods import ComponentKL, CoxKL, FineTune
from compositedistill.workflows import StudentTrainer


def test_coxkl_requires_cox_objective():
    StudentTrainer(CoxObjective(), CoxKL(eta=1.0))

    with pytest.raises(ValueError):
        StudentTrainer(MatchedNCCObjective(n_controls=2, match_columns=["m"]), CoxKL(eta=1.0))


def test_teacher_score_required_for_transfer_fit():
    data = simulate_ncc_survival_data(40, seed=7)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    trainer = StudentTrainer(NCCObjective(n_controls=2), ComponentKL(eta=1.0), device="cpu")

    with pytest.raises(ValueError, match="teacher_score"):
        trainer.fit(
            data[feature_columns].to_numpy(),
            data["event"].to_numpy(),
            data["duration"].to_numpy(),
            epochs=1,
            batch_size=2,
            seed=7,
        )


def test_finetune_requires_teacher_model():
    data = simulate_ncc_survival_data(40, seed=7)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    trainer = StudentTrainer(NCCObjective(n_controls=2), FineTune(), device="cpu")

    with pytest.raises(ValueError, match="teacher_model"):
        trainer.fit(
            data[feature_columns].to_numpy(),
            data["event"].to_numpy(),
            data["duration"].to_numpy(),
            epochs=1,
            batch_size=2,
            seed=7,
        )


def test_finetune_copies_shared_parameters_with_different_input_widths():
    data = simulate_ncc_survival_data(60, seed=7)
    feature_columns = [c for c in data.columns if c.startswith("X")]
    teacher_x = data[feature_columns].to_numpy()
    student_x = data[feature_columns[:8]].to_numpy()

    teacher_model = RiskMLP(input_dim=teacher_x.shape[1], hidden_dim=16, num_layers=2, dropout=0.0)
    student_model = RiskMLP(input_dim=student_x.shape[1], hidden_dim=16, num_layers=2, dropout=0.0)
    with torch.no_grad():
        for _, parameter in teacher_model.named_parameters():
            parameter.fill_(0.25)

    trainer = StudentTrainer(NCCObjective(n_controls=2), FineTune(), device="cpu")
    history = trainer.fit(
        student_x,
        data["event"].to_numpy(),
        data["duration"].to_numpy(),
        teacher_model=teacher_model,
        model=student_model,
        epochs=1,
        batch_size=2,
        learning_rate=0.0,
        seed=7,
    )

    assert len(history["loss"]) == 1
    assert "network.0.weight" not in trainer.transferred_parameters_
    assert "network.4.weight" in trainer.transferred_parameters_
    torch.testing.assert_close(
        trainer.model.state_dict()["network.4.weight"],
        torch.full_like(trainer.model.state_dict()["network.4.weight"], 0.25),
    )

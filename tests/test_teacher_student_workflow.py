import numpy as np

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulate_ncc_survival_data,
)
from compositedistill.workflows import (
    fit_component_kl_with_eta_selection,
    fit_source_teacher,
    make_train_validation_test_split,
)


def test_make_train_validation_test_split_is_deterministic():
    split_a = make_train_validation_test_split(20, seed=7)
    split_b = make_train_validation_test_split(20, seed=7)

    np.testing.assert_array_equal(split_a.train, split_b.train)
    np.testing.assert_array_equal(split_a.validation, split_b.validation)
    np.testing.assert_array_equal(split_a.test, split_b.test)
    assert len(set(split_a.train) & set(split_a.validation)) == 0
    assert len(set(split_a.train) & set(split_a.test)) == 0
    assert len(split_a.train) + len(split_a.validation) + len(split_a.test) == 20


def test_component_kl_eta_selection_workflow_runs_for_ncc():
    source = simulate_ncc_survival_data(120, seed=11)
    target = simulate_ncc_survival_data(140, seed=12)
    feature_columns = [c for c in target.columns if c.startswith("X")]

    objective = NCCObjective(n_controls=2)
    teacher = fit_source_teacher(
        objective,
        source[feature_columns].to_numpy(),
        source["event"].to_numpy(),
        source["duration"].to_numpy(),
        epochs=1,
        batch_size=4,
        seed=11,
        device="cpu",
    )
    target_X = target[feature_columns].to_numpy()
    result = fit_component_kl_with_eta_selection(
        objective,
        target_X,
        target["event"].to_numpy(),
        target["duration"].to_numpy(),
        teacher_score=teacher.predict_risk(target_X),
        eta_values=(0.0, 1.0),
        epochs=1,
        batch_size=4,
        seed=12,
        device="cpu",
    )

    assert result.selection.best_eta in {0.0, 1.0}
    assert result.selection.validation_metric == "predictive_deviance"
    assert set(result.selection.validation_metrics) == {0.0, 1.0}
    assert result.test_metrics["predictive_deviance"] >= 0.0


def test_matched_workflow_selects_on_stratified_predictive_deviance():
    source = simulate_matched_ncc_survival_data(160, seed=21)
    target = simulate_matched_ncc_survival_data(180, seed=22)
    feature_columns = [c for c in target.columns if c.startswith("X")]
    match_columns = ["match_age_group", "match_binary"]

    objective = MatchedNCCObjective(n_controls=2, match_columns=match_columns)
    teacher = fit_source_teacher(
        objective,
        source[feature_columns].to_numpy(),
        source["event"].to_numpy(),
        source["duration"].to_numpy(),
        match_values_source=source[match_columns].to_numpy(),
        epochs=1,
        batch_size=4,
        seed=21,
        device="cpu",
    )
    target_X = target[feature_columns].to_numpy()
    result = fit_component_kl_with_eta_selection(
        objective,
        target_X,
        target["event"].to_numpy(),
        target["duration"].to_numpy(),
        teacher_score=teacher.predict_risk(target_X),
        match_values=target[match_columns].to_numpy(),
        eta_values=(0.0, 1.0),
        epochs=1,
        batch_size=4,
        seed=22,
        device="cpu",
    )

    assert result.selection.validation_metric == "stratified_predictive_deviance"
    assert result.test_metrics["stratified_predictive_deviance"] >= 0.0

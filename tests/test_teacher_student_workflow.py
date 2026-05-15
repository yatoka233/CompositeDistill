import numpy as np

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulate_ncc_survival_data,
)
from compositedistill.workflows import (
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


def test_source_teacher_workflow_runs_for_ncc():
    source = simulate_ncc_survival_data(120, seed=11)
    feature_columns = [c for c in source.columns if c.startswith("X")]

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
    risk = teacher.predict_risk(source[feature_columns].to_numpy())
    assert risk.shape == (len(source),)


def test_source_teacher_workflow_runs_for_matched_ncc():
    source = simulate_matched_ncc_survival_data(160, seed=21)
    feature_columns = [c for c in source.columns if c.startswith("X")]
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
    risk = teacher.predict_risk(source[feature_columns].to_numpy())
    assert risk.shape == (len(source),)

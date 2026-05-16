import numpy as np

from compositedistill.evaluation import (
    concordance_index,
    integrated_brier_score_from_risk,
    mean_auc,
    predictive_deviance,
    stratified_concordance_index,
    stratified_predictive_deviance,
    time_dependent_auc,
)


def test_concordance_index_perfect_and_reversed():
    event = np.array([1, 1, 0])
    time = np.array([1.0, 2.0, 3.0])

    assert concordance_index(event, time, np.array([3.0, 2.0, 1.0])) == 1.0
    assert concordance_index(event, time, np.array([1.0, 2.0, 3.0])) == 0.0


def test_stratified_concordance_index():
    event = np.array([1, 0, 1, 0])
    time = np.array([1.0, 2.0, 1.0, 2.0])
    risk = np.array([2.0, 1.0, 3.0, 0.0])
    strata = np.array([0, 0, 1, 1])

    assert stratified_concordance_index(event, time, risk, strata) == 1.0


def test_predictive_deviance_is_finite():
    event = np.array([1, 0, 0])
    time = np.array([1.0, 2.0, 3.0])
    risk = np.array([0.2, -0.1, 0.3])

    assert predictive_deviance(event, time, risk) >= 0.0


def test_stratified_predictive_deviance_is_finite():
    event = np.array([1, 0, 1, 0])
    time = np.array([1.0, 2.0, 1.0, 2.0])
    risk = np.array([2.0, 1.0, 3.0, 0.0])
    strata = np.array([0, 0, 1, 1])

    assert stratified_predictive_deviance(event, time, risk, strata) >= 0.0


def test_time_dependent_auc_and_mean_auc_are_finite():
    event = np.array([1, 1, 0, 1, 0, 1, 0, 0])
    time = np.array([1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0])
    risk = np.array([2.8, 2.4, 1.2, 1.9, 0.8, 1.3, 0.4, 0.1])
    times, auc, mean_value = time_dependent_auc(event, time, risk)

    assert times.shape == auc.shape
    assert np.isfinite(auc).all()
    assert np.isfinite(mean_value)
    assert np.isfinite(mean_auc(event, time, risk))


def test_integrated_brier_score_from_risk_is_finite():
    event = np.array([1, 1, 0, 1, 0, 1, 0, 0])
    time = np.array([1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0])
    risk = np.array([2.8, 2.4, 1.2, 1.9, 0.8, 1.3, 0.4, 0.1])
    ibs = integrated_brier_score_from_risk(event, time, risk)

    assert np.isfinite(ibs)
    assert 0.0 <= ibs <= 1.0

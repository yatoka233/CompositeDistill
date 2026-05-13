import numpy as np

from compositedistill.evaluation import (
    concordance_index,
    predictive_deviance,
    stratified_concordance_index,
    stratified_predictive_deviance,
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

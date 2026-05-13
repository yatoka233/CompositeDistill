import numpy as np

from compositedistill.sampling import sample_ncc_strata


def test_sample_ncc_strata_has_one_case_first():
    event = np.array([1, 0, 1, 0, 0])
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    strata = sample_ncc_strata(event, time, n_controls=2, seed=1)

    assert len(strata) == 2
    for stratum in strata:
        assert event[stratum[0]] == 1
        assert len(stratum) >= 2


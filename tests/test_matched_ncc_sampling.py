import numpy as np

from compositedistill.sampling import sample_matched_ncc_strata


def test_sample_matched_ncc_respects_match_values():
    event = np.array([1, 0, 0, 1, 0, 0])
    time = np.array([1.0, 2.0, 3.0, 1.5, 4.0, 5.0])
    match_values = np.array([[0], [0], [1], [1], [1], [0]])

    strata = sample_matched_ncc_strata(event, time, match_values, n_controls=2, seed=1)

    assert strata
    for stratum in strata:
        case_match = match_values[stratum[0]].tolist()
        for idx in stratum[1:]:
            assert match_values[idx].tolist() == case_match


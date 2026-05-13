from compositedistill import ComponentKL, MatchedNCCObjective, NCCObjective, RiskMLP, StudentTrainer


def test_public_imports():
    ncc = NCCObjective(n_controls=2)
    matched = MatchedNCCObjective(n_controls=2, match_columns=["m"])
    transfer = ComponentKL(eta=1.0)

    assert StudentTrainer(ncc).is_distilled is False
    assert StudentTrainer(matched, transfer).is_distilled is True
    assert RiskMLP(input_dim=3)

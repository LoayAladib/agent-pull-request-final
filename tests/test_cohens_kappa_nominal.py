from risk_escape.validation.codebook import cohens_kappa_nominal


def test_nominal_kappa_perfect_agreement() -> None:
    labels = ["miss", "silent_review", "expected_change"] * 10
    assert cohens_kappa_nominal(labels, labels) == 1.0


def test_nominal_kappa_on_qualitative_scores_file() -> None:
    import json
    from pathlib import Path

    import pandas as pd
    import pytest

    validation = Path(__file__).resolve().parents[1] / "validation"
    sample = validation / "qualitative_escape_sample.csv"
    if not sample.exists():
        pytest.skip("requires the private qualitative coding sample")
    scores = json.loads((validation / "qualitative_escape_scores.json").read_text())
    df = pd.read_csv(sample)
    k = cohens_kappa_nominal(df["coder_a_label"].astype(str).tolist(), df["coder_b_label"].astype(str).tolist())
    assert k == scores["cohens_kappa"]
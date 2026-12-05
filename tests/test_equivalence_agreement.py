"""Tests for TOST equivalence and independent-annotator scoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from risk_escape.analysis.equivalence import tost_two_proportions
from risk_escape.validation.agreement import score_annotations


def test_tost_equivalent_at_3pp_not_at_2pp_for_overall_prevalence():
    # Overall matched prevalence from the CEM summary: 115/1136 agent vs 122/1136 human
    at_2 = tost_two_proportions(115, 122, 1136, margin_pp=2.0)
    at_3 = tost_two_proportions(115, 122, 1136, margin_pp=3.0)
    assert at_2["equivalent"] is False
    assert at_3["equivalent"] is True
    assert at_3["p_tost"] == pytest.approx(0.0315, abs=5e-4)
    assert at_3["ci90_pp"][0] < 0 < at_3["ci90_pp"][1]


def test_tost_identical_rates_are_equivalent_at_any_positive_margin():
    res = tost_two_proportions(50, 50, 1000, margin_pp=2.0)
    assert res["diff_pp"] == 0.0
    assert res["equivalent"] is True


def test_tost_rejects_large_difference():
    res = tost_two_proportions(300, 100, 1000, margin_pp=5.0)
    assert res["equivalent"] is False


def test_score_annotations_on_synthetic_labels(tmp_path: Path):
    key = pd.DataFrame(
        {
            "item_id": ["V000", "V001", "V002", "V003", "V004"],
            "pr_id": [1, 2, 3, 4, 5],
            "indicator_id": ["D1", "D1", "S1", "C1", "C1"],
            "codebook_label": [1, 1, 0, 1, 0],
            "codebook_reason": ["a", "a", "b", "c", "d"],
        }
    )
    sheet = pd.DataFrame(
        {
            "item_id": key["item_id"],
            "indicator_category": ["RC1", "RC1", "RC2", "RC4", "RC4"],
            "file_path": ["x"] * 5,
            "added_line": ["x"] * 5,
            "annotator_label_1_or_0": ["1", "0", "0", "1", ""],
            "annotator_note": [""] * 5,
        }
    )
    key_path = tmp_path / "key.csv"
    sheet_path = tmp_path / "sheet.csv"
    key.to_csv(key_path, index=False)
    sheet.to_csv(sheet_path, index=False)
    res = score_annotations(sheet_path, key_path)
    assert res["n_labelled"] == 4
    assert res["n_unlabelled"] == 1
    assert res["overall"]["annotator_tp"] == 2
    assert res["by_category"]["RC1"]["n"] == 2
    assert res["by_category"]["RC1"]["precision_pct"] == 50.0
    # Unlabelled rows are excluded; agreement is computed on the labelled four
    assert 0.0 <= res["overall"]["agreement_pct"] <= 100.0

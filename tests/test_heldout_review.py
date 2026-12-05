"""Single-review held-out suggestions and guide labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from risk_escape.validation.guide_label import guide_label
from scripts.suggest_heldout_labels import suggest

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "validation" / "heldout"


@pytest.mark.parametrize("strict", [True, False])
def test_guide_label_rc3_action_references(strict):
    fp = ".github/workflows/ci.yml"
    assert guide_label("RC3", fp, "  - uses: actions/checkout@v4", strict=strict) == 1
    assert guide_label("RC3", fp, '  - uses: "actions/checkout@main" # reason', strict=strict) == 1
    assert guide_label("RC3", fp, "  - uses: actions/checkout@" + "a" * 40, strict=strict) == 0
    assert guide_label("RC3", fp, "  - uses: ./local/action", strict=strict) == 0
    assert guide_label("RC3", fp, "  - uses: docker://image@sha256:" + "a" * 64, strict=strict) == 0
    assert guide_label("RC3", fp, "  actions: write", strict=strict) == 1


def test_suggestions_leave_ambiguous_and_secret_items_unlabelled():
    fp = ".github/workflows/ci.yml"
    assert suggest("RC3", fp, "- uses: actions/checkout@v4")[0] == "1"
    assert suggest("RC3", fp, "- uses: actions/checkout@" + "a" * 40)[0] == "0"
    assert suggest("RC2", "src/config.py", "password = 'example'")[0] == ""
    assert suggest("RC1", "requirements.txt", "package==1.0")[0] == ""


def test_heldout_sheet_has_single_reviewer_columns():
    sheet = HELDOUT / "annotation_sheet_heldout_blinded.csv"
    if not sheet.exists():
        pytest.skip("held-out assets missing")
    df = pd.read_csv(sheet)
    assert "annotator_label_1_or_0" in df.columns
    assert "annotator_b_label_1_or_0" not in df.columns
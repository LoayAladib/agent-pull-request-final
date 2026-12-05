"""Held-out dual annotator scoring and guide labels."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from risk_escape.validation.guide_label import guide_label
from risk_escape.validation.heldout_agreement import score_heldout_dual

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "validation" / "heldout"


def test_guide_label_rc3_mutable_tag():
    fp = ".github/workflows/ci.yml"
    line = "  - uses: actions/checkout@v4"
    assert guide_label("RC3", fp, line, strict=True) == 0
    assert guide_label("RC3", fp, line, strict=False) == 1


def test_score_heldout_dual_matches_json():
    sheet = HELDOUT / "annotation_sheet_heldout_blinded.csv"
    key = HELDOUT / "annotation_key_heldout_DO_NOT_SHARE.csv"
    json_path = HELDOUT / "heldout_agreement.json"
    if not sheet.exists() or not key.exists():
        pytest.skip("held-out assets missing")
    live = score_heldout_dual(sheet, key)
    if json_path.exists():
        frozen = json.loads(json_path.read_text(encoding="utf-8"))
        assert live["cohens_kappa_annotators"] == pytest.approx(frozen["cohens_kappa_annotators"], abs=1e-4)
        assert live["adjudicated"]["precision_pct"] == frozen["adjudicated"]["precision_pct"]


def test_heldout_sheet_has_dual_columns():
    sheet = HELDOUT / "annotation_sheet_heldout_blinded.csv"
    if not sheet.exists():
        pytest.skip("held-out sheet missing")
    df = pd.read_csv(sheet)
    assert "annotator_b_label_1_or_0" in df.columns
    for col in ("annotator_label_1_or_0", "annotator_b_label_1_or_0"):
        vals = pd.to_numeric(df[col], errors="coerce")
        assert vals.notna().all() and set(vals.astype(int).unique()) <= {0, 1}
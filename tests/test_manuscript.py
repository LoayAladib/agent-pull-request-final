"""Verify the Elsevier IST manuscript is self-contained and matches generated tables."""

from __future__ import annotations

import re

import pytest

from risk_escape.config import GENERATED_DIR, RAW_RESULTS_DIR, TEX_DIR

MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
HIGHLIGHTS = TEX_DIR / "Highlights.tex"
GENERATED_TABLES = GENERATED_DIR / "tables.tex"
SUMMARY_JSON = RAW_RESULTS_DIR / "summary.json"
FIGURES = ("forest_rq1", "escape_by_size", "persistence_km", "chance_localization")


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="IST manuscript not written yet")
def test_ist_manuscript_is_self_contained_and_clean():
    text = MANUSCRIPT.read_text(encoding="utf-8")
    assert "\\documentclass[review,12pt]{elsarticle}" in text
    assert "\\journal{Information and Software Technology}" in text
    assert "\\bibliographystyle{elsarticle-num}" in text
    assert "\\input{generated/" not in text
    assert "\\ph{" not in text
    assert "VERIFY" not in text
    assert "mint before final submission" not in text
    assert "manuscript injection" not in text

    for stem in FIGURES:
        assert (TEX_DIR / "figures" / f"{stem}.png").exists(), f"missing tex/figures/{stem}.png"
        assert f"figures/{stem}.png" in text
        assert f"figures/{stem}.pdf" not in text

    # Ensure no '(retained)' label appears on RC5 or excluded indicators
    assert "RC5---Insecure code patterns (retained)" not in text
    assert "RC1 --- Dependency and supply chain (retained)" not in text or ("D4 &" not in text.split("\\label{tab:rc1}")[1].split("\\end{table}")[0])


@pytest.mark.skipif(not HIGHLIGHTS.exists(), reason="highlights file not written yet")
def test_highlights_meet_elsevier_85_char_limit():
    bullets = [ln.strip()[len("\\item "):] for ln in HIGHLIGHTS.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("\\item ")]
    assert 3 <= len(bullets) <= 5, f"Elsevier expects 3-5 highlights, got {len(bullets)}"
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"


@pytest.mark.skipif(not (MANUSCRIPT.exists() and GENERATED_TABLES.exists()), reason="no generated tables yet")
def test_manuscript_contains_generated_tables_verbatim():
    text = MANUSCRIPT.read_text(encoding="utf-8")
    generated = GENERATED_TABLES.read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", generated, flags=re.S)
    kept = [
        t
        for t in tables
        if (m := re.search(r"\\label\{(tab:[^}]+)\}", t)) and m.group(1) in text
    ]
    assert len(kept) >= 8, f"Expected >= 8 generated tables in manuscript, found {len(kept)}"
    missing = []
    for table in kept:
        for line in table.splitlines():
            s = line.strip()
            if s and not s.startswith("%") and s not in text:
                missing.append(s)
    assert not missing, f"IST manuscript out of date with {GENERATED_TABLES}: {missing[:5]}"

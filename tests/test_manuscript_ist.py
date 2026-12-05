"""Verify the Elsevier IST manuscript bundle and author metadata in both journal versions."""

from __future__ import annotations

import re

import pytest

from risk_escape.config import GENERATED_DIR, PROJECT_ROOT, TEX_DIR

IST_MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
SOURCE_MANUSCRIPT = PROJECT_ROOT / "archive" / "manuscript-springer-original.tex"
GENERATED_TABLES = GENERATED_DIR / "tables.tex"
ORCID_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")


def _abstract_word_count(text: str) -> int:
    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, flags=re.S)
    assert match, "abstract environment missing"
    body = re.sub(r"\\[a-zA-Z]+\*?", " ", match.group(1))
    body = re.sub(r"[\\${}~^_%&]", " ", body)
    return len(body.split())


@pytest.mark.skipif(not IST_MANUSCRIPT.exists(), reason="IST manuscript not written yet")
def test_ist_template_journal_and_numbered_references():
    text = IST_MANUSCRIPT.read_text(encoding="utf-8")
    assert "\\documentclass[review,12pt]{elsarticle}" in text
    assert "\\journal{Information and Software Technology}" in text
    assert "\\bibliographystyle{elsarticle-num}" in text
    assert "authoryear" not in text
    assert "\\input{generated/" not in text
    assert "VERIFY" not in text
    assert "Phase" not in text


@pytest.mark.skipif(not IST_MANUSCRIPT.exists(), reason="IST manuscript not written yet")
def test_ist_abstract_is_structured_and_within_300_words():
    text = IST_MANUSCRIPT.read_text(encoding="utf-8")
    for label in ("Context:", "Objective:", "Method:", "Results:", "Conclusions:"):
        assert label in text, f"structured abstract missing {label}"
    words = _abstract_word_count(text)
    assert words <= 300, f"IST abstract has {words} words (limit 300)"


@pytest.mark.skipif(not IST_MANUSCRIPT.exists(), reason="IST manuscript not written yet")
def test_ist_keywords_within_limit():
    text = IST_MANUSCRIPT.read_text(encoding="utf-8")
    block = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", text, flags=re.S)
    assert block, "keyword block missing"
    count = len(block.group(1).split("\\sep")) if "\\sep" in block.group(1) else 1
    assert 1 <= count <= 6, f"IST allows at most 6 keywords, found {count}"


@pytest.mark.skipif(not SOURCE_MANUSCRIPT.exists(), reason="source manuscript.tex not present")
def test_orcids_match_source_manuscript():
    manuscript = IST_MANUSCRIPT
    if not manuscript.exists():
        pytest.skip(f"{manuscript.name} not written yet")
    source_ids = set(ORCID_RE.findall(SOURCE_MANUSCRIPT.read_text(encoding="utf-8")))
    assert source_ids, "no ORCIDs found in source manuscript.tex"
    manuscript_ids = set(ORCID_RE.findall(manuscript.read_text(encoding="utf-8")))
    assert source_ids <= manuscript_ids, f"ORCIDs drift from source: {source_ids - manuscript_ids}"


@pytest.mark.skipif(not (IST_MANUSCRIPT.exists() and GENERATED_TABLES.exists()), reason="no generated tables yet")
def test_ist_contains_generated_tables_verbatim():
    text = IST_MANUSCRIPT.read_text(encoding="utf-8")
    generated = GENERATED_TABLES.read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", generated, flags=re.S)
    kept = [
        t
        for t in tables
        if (m := re.search(r"\\label\{(tab:[^}]+)\}", t)) and m.group(1) in text
    ]
    assert len(kept) >= 8, f"Expected >= 8 generated tables in IST manuscript, found {len(kept)}"
    missing = []
    for table in kept:
        for line in table.splitlines():
            s = line.strip()
            if s and not s.startswith("%") and s not in text:
                missing.append(s)
    assert not missing, f"IST manuscript out of date with {GENERATED_TABLES}: {missing[:5]}"

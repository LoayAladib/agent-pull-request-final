"""Enforce Information and Software Technology (IST) author-guideline rules on the submission files."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEX_DIR = PROJECT_ROOT / "tex"
IST_MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
HIGHLIGHTS = TEX_DIR / "highlights.tex"
REFERENCES = TEX_DIR / "references.bib"
pytestmark = pytest.mark.skipif(
    not (IST_MANUSCRIPT.exists() and HIGHLIGHTS.exists() and REFERENCES.exists()),
    reason="requires the private IST manuscript files",
)


def _text() -> str:
    return IST_MANUSCRIPT.read_text(encoding="utf-8")


def test_highlights_are_separate_file_with_3_to_5_bullets_of_max_85_chars() -> None:
    assert "highlights" in HIGHLIGHTS.name.lower()
    assert "\\begin{highlights}" not in _text(), "highlights must be a separate file, not in the manuscript"
    bullets = [line.strip()[len("\\item "):] for line in HIGHLIGHTS.read_text(encoding="utf-8").splitlines() if line.strip().startswith("\\item ")]
    assert 3 <= len(bullets) <= 5, f"IST requires 3-5 highlights, found {len(bullets)}"
    too_long = [(len(b), b) for b in bullets if len(b) > 85]
    assert not too_long, f"highlights over 85 characters: {too_long}"


def test_keywords_between_1_and_7_without_multiword_and_or_of_phrases() -> None:
    block = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", _text(), flags=re.S)
    assert block, "keyword block missing"
    keywords = [k.strip() for k in block.group(1).split("\\sep")]
    assert 1 <= len(keywords) <= 6, f"IST allows at most 6 keywords, found {len(keywords)}"
    offenders = [k for k in keywords if re.search(r"\b(and|of)\b", k)]
    assert not offenders, f"keywords should avoid 'and'/'of' phrases: {offenders}"


def test_generative_ai_declaration_uses_required_title_and_precedes_references() -> None:
    text = _text()
    title = "\\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}"
    assert title in text
    assert "During the preparation of this work the authors used" in text
    assert "draft and revise text" not in text
    assert "check and refine manuscript language" in text
    assert "take full responsibility for the content of the published article" in text
    assert "Section~\\ref{sec:overview}" in text, "research-process use of AI must be described in the methods"
    assert text.index(title) < text.index("\\bibliographystyle{"), "GenAI declaration must precede the reference list"


def test_funding_statement_matches_ist_wording_when_no_grant() -> None:
    assert (
        "This research did not receive any specific grant from funding agencies in the public, "
        "commercial, or not-for-profit sectors."
    ) in _text()


def test_data_availability_does_not_defer_deposit_to_publication() -> None:
    text = _text()
    section = re.search(r"\\section\*\{Data availability\}(.*?)\\section\*", text, flags=re.S)
    assert section, "Data availability section missing"
    assert "upon publication" not in section.group(1)
    assert "will be archived" not in section.group(1)
    assert "doi.org" in section.group(1), "IST Option C requires a repository link"


def test_every_reference_is_cited_and_every_citation_is_defined() -> None:
    text = _text()
    keys = re.findall(r"@\w+\{([^,]+),", REFERENCES.read_text(encoding="utf-8"))
    cited = set()
    for group in re.findall(r"\\cite[pt]?\{([^}]*)\}", text):
        cited.update(k.strip() for k in group.split(","))
    uncited = [k for k in keys if k not in cited]
    assert not uncited, f"references never cited in the manuscript: {uncited}"
    undefined = sorted(cited - set(keys))
    assert not undefined, f"citations missing from references.bib: {undefined}"


def test_numbered_style_uses_ltwa_journal_abbreviations() -> None:
    bib = REFERENCES.read_text(encoding="utf-8")
    for full in ("Political Analysis", "Psychological Bulletin", "Journal of the Royal Statistical Society: Series B"):
        assert f"journal = {{{full}}}" not in bib, f"journal name not abbreviated per LTWA: {full}"


def test_abbreviations_defined_at_first_use() -> None:
    text = _text()
    assert "exact McNemar test" in text
    assert "changed lines of code (LOC)" in text
    assert text.index("changed lines of code (LOC)") < text.index("LOC (log)")
    assert "Common Vulnerabilities and Exposures" in text

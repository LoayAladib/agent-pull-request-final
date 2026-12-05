"""Structure checks for the review-coverage framing of the IST manuscript."""

from __future__ import annotations

import re

import pytest

from risk_escape.config import TEX_DIR

MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
if not MANUSCRIPT.exists():
    pytest.skip("requires the private IST manuscript", allow_module_level=True)
TEXT = MANUSCRIPT.read_text(encoding="utf-8")
FROZEN = ("D1", "D2", "D3", "D7", "S1", "S3", "W1", "W3", "C1", "C2")


def _table(label: str) -> str:
    m = re.search(r"\\begin\{table\}(?:(?!\\end\{table\}).)*?\\label\{" + re.escape(label) + r"\}.*?\\end\{table\}", TEXT, flags=re.S)
    assert m, f"table {label} missing"
    return m.group(0)


def test_title_names_review_localization() -> None:
    title = re.search(r"\\title\{(.*?)\}\n", TEXT).group(1)
    assert "Review Escape" in title and "Risk Persistence" in title


def test_every_frozen_indicator_has_a_rationale_row() -> None:
    rationale = _table("tab:rationale")
    for ident in FROZEN:
        assert re.search(rf"(^|\n){ident}[ ,]|(^|\n)S1, S3", rationale) or ident in rationale, ident
    assert "\\citep" in rationale


def test_framework_covers_five_stages_and_all_rqs() -> None:
    framework = _table("tab:framework")
    for stage in ("introduction", "visibility", "localisation", "escape", "persistence"):
        assert stage in framework.lower(), stage
    for rq in ("RQ1", "RQ2", "RQ3", "RQ4"):
        assert rq in framework


def test_five_contributions_and_implications_table() -> None:
    assert "This paper makes five contributions." in TEXT
    for tag in ("C1", "C2", "C3", "C4", "C5"):
        assert f"\\textbf{{{tag}," in TEXT
    implications = _table("tab:implications")
    for audience in ("tool builders", "Agent designers", "Review teams"):
        assert audience in implications


def test_threat_table_does_not_claim_propensity_matching() -> None:
    assert "propensity" not in TEXT.lower()
    assert "tab:threats" in TEXT


def test_robustness_tables_live_in_the_appendix() -> None:
    appendix = TEXT[TEXT.index("\\appendix") :]
    for label in ("tab:pilot", "tab:cem_specs", "tab:attention", "tab:sensitivity", "tab:escape"):
        assert f"\\label{{{label}}}" in appendix, label


def test_review_escape_is_the_central_construct() -> None:
    text = TEXT
    assert "We introduce \\emph{review escape} as a new review-assurance construct" in text
    assert "Definition~3 gives the formal definition" in text
    assert "five-stage framework" in text
    assert "inline comments often do not document attention near flagged changes" in text
    assert "Contrary to the assumption that review acts as an effective safeguard" not in text
    assert "\\textbf{Limited evidence of systematically localised review attention (RQ2).}" in text
    assert "Review escape means that no inline comment falls near a risky hunk" in text


def test_novelty_statement_in_introduction_and_conclusion() -> None:
    text = TEXT
    assert text.count("Existing studies examine what agents change.") == 2
    assert "We examine whether review attention reaches those changes and whether risk survives afterwards." in text


def test_takeaway_figure_and_interventions() -> None:
    text = TEXT
    assert "\\label{fig:takeaway}" in text
    assert "recommended interventions have not been evaluated" in text
    for name in (
        "risk highlighting",
        "SHA pinning checks",
        "permission review prompts",
        "review gates",
        "review assignment and advisory checks",
    ):
        assert name in text, name
    assert "What might code-hosting platforms and agent builders evaluate?" in text

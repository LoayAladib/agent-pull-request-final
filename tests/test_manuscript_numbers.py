"""Verify every quantitative claim in the IST manuscript matches results/raw/summary.json."""

from __future__ import annotations

import csv
import json
from collections import Counter

import pytest

from risk_escape.config import PROJECT_ROOT, RAW_RESULTS_DIR, TEX_DIR
from risk_escape.reporting.tables import _hu

MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
SUMMARY_JSON = RAW_RESULTS_DIR / "summary.json"

pytestmark = pytest.mark.skipif(
    not (MANUSCRIPT.exists() and SUMMARY_JSON.exists()),
    reason="requires both compiled summary.json and IST manuscript",
)


def tex_int(val: int) -> str:
    return f"{int(val):,}".replace(",", "{,}")


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text() -> str:
    return MANUSCRIPT.read_text(encoding="utf-8")


def test_funnel_and_pilot_numbers(summary: dict, text: str):
    f = summary["funnel"]
    for key in (
        "step0_curated",
        "step2_retrievable_diff",
        "step3_merged",
        "step4_merged_with_patch",
        "step5_inline_any_user",
        "step5_inline_non_author_human",
    ):
        assert tex_int(f[key]) in text, f"Missing funnel count {key}={f[key]}"

    pilot = summary["pilot"]
    assert tex_int(pilot["n_with_patch"]) in text
    assert f"{_hu(pilot['any_candidate_pct'], 1)}\\%" in text or f"{_hu(pilot['any_candidate_pct'], 2)}" in text
    assert f"{_hu(pilot['any_frozen_pct'], 1)}\\%" in text or f"{_hu(pilot['any_frozen_pct'], 2)}" in text


def test_cem_exact_and_coarsened_numbers(summary: dict, text: str):
    cem = summary["cem_exact"]
    coarse = summary["cem_coarsened"]
    assert tex_int(cem["n_matched_pairs"]) in text
    assert tex_int(cem["n_matched_strata"]) in text
    assert f"{_hu(cem['l1_before'], 3)}" in text
    assert f"{_hu(cem['l1_after'], 3)}" in text
    assert tex_int(coarse["n_matched_pairs"]) in text


def test_rq2_rq3_escape_and_attention_numbers(summary: dict, text: str):
    ea = summary["escape_agent_d3"]
    eh = summary["escape_human_d3"]
    assert tex_int(ea["n_risky_prs"]) in text
    assert f"{_hu(ea['rer_pct'], 1)}\\%" in text
    assert f"{_hu(ea['rer_ci'][0], 1)}--{_hu(ea['rer_ci'][1], 1)}" in text
    assert f"{_hu(ea['any_review_pct'], 1)}\\%" in text

    assert tex_int(eh["n_risky_prs"]) in text
    assert f"{_hu(eh['rer_pct'], 1)}\\%" in text
    assert f"{_hu(eh['rer_ci'][0], 1)}--{_hu(eh['rer_ci'][1], 1)}" in text

    # No '---' placeholders in attention comparison table
    att_sec = text.split("\\label{tab:attention}")[1].split("\\end{table}")[0]
    assert "---" not in att_sec


def test_sensitivity_and_regression_numbers(summary: dict, text: str):
    for row in summary["escape_sensitivity_delta"]:
        assert f"{_hu(row['rer_pct'], 1)}" in text
    for sg in summary["escape_comment_density"]["subgroups"]:
        assert tex_int(sg["n_prs"]) in text
        assert f"{_hu(sg['rer_pct'], 1)}" in text
    nodocs = summary["sensitivity_no_docs_agent_cfg"]
    assert tex_int(nodocs["n_risky_prs"]) in text
    assert f"{_hu(nodocs['rer_pct'], 1)}" in text

    reg = summary["regression"]
    assert tex_int(reg["n_clusters"]) in text
    assert tex_int(reg["n_obs"]) in text


def test_rq4_kaplan_meier_consistency_and_validation(summary: dict, text: str):
    pers = summary["persistence"]
    km = pers["kaplan_meier"]
    assert tex_int(pers["cloned_prs"]) in text
    assert tex_int(pers["n_instances"]) in text
    for cat, vals in km["by_category"].items():
        assert round(vals["surv_90d_pct"] + vals["removed_km_90d_pct"], 1) == 100.0
        assert f"{_hu(vals['surv_90d_pct'], 1)}" in text

    if "random_sample_prs" in pers:
        assert tex_int(pers["random_sample_prs"]) in text
        assert tex_int(pers["random_sample_cloned_prs"]) in text
        assert f"{_hu(km['overall']['surv_365d_pct'], 1)}" in text

    val = summary["validation"]
    assert f"{_hu(val['frozen_overall']['precision_pct'], 1)}\\%" in text
    assert f"{_hu(val['overall']['precision_pct'], 1)}\\%" in text
    audit = val["recall_audit"]
    assert audit["misses"] == 0
    assert f"No frozen indicator was observed in the {audit['n_unflagged_prs']} sampled unflagged PRs" in text
    assert "98.1" not in text


def test_chance_baseline_and_within_repo_numbers(summary: dict, text: str):
    ch = summary.get("chance_agent")
    if not ch:
        pytest.skip("summary predates the chance baseline")
    assert f"{_hu(ch['overall']['chance_rer_pct'], 1)}" in text
    ch_h = summary.get("chance_human") or {}
    if ch_h.get("overall"):
        assert f"{_hu(ch_h['overall']['chance_rer_pct'], 1)}" in text

    wr = summary["within_repo"]
    assert tex_int(wr["n_shared_repos"]) in text
    t = wr["any_indicator"]["terms"][0]
    assert f"{_hu(t['or'], 2)}" in text
    assert f"{_hu(t['ci'][0], 2)}--{_hu(t['ci'][1], 2)}" in text

    for row in summary["per_agent"]:
        assert tex_int(row["merged_prs"]) in text


def test_d7_timing_numbers(summary: dict, text: str):
    d7 = summary.get("d7_timing")
    if not d7:
        pytest.skip("summary predates the D7 timing split")
    assert tex_int(d7["agent_merged_prs_later_disclosed_only"]) in text


def test_replacement_review_numbers(text: str):
    review = json.loads((PROJECT_ROOT / "validation" / "review_summary.json").read_text(encoding="utf-8"))
    table = text.split("\\label{tab:heldout_precision}", 1)[0].rsplit("\\begin{table}", 1)[1]
    for category, row in review["categories"].items():
        assert row["sampled"] == row["confirmed_positive"] + row["unresolved"]
        assert f"{category} & {row['sampled']} & {row['confirmed_positive']} & {row['unresolved']}" in table
    for field in ("sampled", "confirmed_positive", "unresolved"):
        total = "sample_size" if field == "sampled" else field
        assert sum(row[field] for row in review["categories"].values()) == review[total]
    assert f"Frozen (RC1--RC4) & {review['sample_size']} & {review['confirmed_positive']} & {review['unresolved']}" in table
    assert "unresolved entries are not negative labels" in table
    assert "single-person, rule-assisted review" in table


def test_replacement_review_matches_private_suggestions():
    review_dir = PROJECT_ROOT / "validation" / "heldout"
    review = json.loads((PROJECT_ROOT / "validation" / "review_summary.json").read_text(encoding="utf-8"))
    suggestions_path = review_dir / "rule_suggestions.csv"
    sheet_path = review_dir / "annotator_a.csv"
    if not suggestions_path.exists() or not sheet_path.exists():
        pytest.skip("requires the private replacement review files")
    with suggestions_path.open(newline="", encoding="utf-8-sig") as f:
        suggestions = list(csv.DictReader(f))
    with sheet_path.open(newline="", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    by_id = {row["item_id"]: row for row in suggestions}
    assert len(by_id) == len(suggestions) == len(sheet) == review["sample_size"]
    assert len({row["item_id"] for row in sheet}) == review["sample_size"]
    assert set(by_id) == {row["item_id"] for row in sheet}
    counts = Counter(
        (row["indicator_category"], by_id[row["item_id"]]["suggested_label"])
        for row in sheet
    )
    assert {label for _, label in counts} == {"", "1"}
    for category, row in review["categories"].items():
        assert counts[category, "1"] == row["confirmed_positive"]
        assert counts[category, ""] == row["unresolved"]


def test_pilot_and_matched_prevalence_narrative(summary: dict, text: str):
    results = text.split("\\section{Results}", 1)[1].split("\\subsection{Review localisation", 1)[0]
    pilot = summary["pilot"]
    assert f"{_hu(pilot['any_candidate_pct'], 2)}\\% of PRs with patch text" in results
    assert f"{_hu(pilot['any_frozen_pct'], 2)}\\% at least one of the ten frozen indicators" in results
    cem = summary["cem_exact"]
    assert (
        f"{_hu(cem['overall_agent_risky_pct'], 2)}\\% of agent PRs and "
        f"{_hu(cem['overall_human_risky_pct'], 2)}\\% of human PRs"
    ) in results


def test_chance_and_review_status_narratives(summary: dict, text: str):
    localisation = text.split("\\subsection{Review localisation", 1)[1].split("\\subsection{Review escape", 1)[0]
    chance = summary["chance_agent"]["overall"]
    assert (
        f"{_hu(chance['observed_rer_pct'], 1)}\\% of risky reviewed agent PRs escape under the anchor rule, "
        f"against {_hu(chance['chance_rer_pct'], 1)}\\% expected by chance"
    ) in localisation
    assert chance["difference_pp"] > 0
    assert f"The observed escape rate is {_hu(chance['difference_pp'], 1)} points higher" in localisation

    persistence = text.split("\\subsection{Persistence after merge", 1)[1].split("\\subsection{Detector validation}", 1)[0]
    km = summary["persistence"]["kaplan_meier"]["by_review_attention"]
    assert (
        f"30-day survival of {_hu(km['localized']['surv_30d_pct'], 1)}\\%, compared with "
        f"{_hu(km['escaped_reviewed']['surv_30d_pct'], 1)}\\%"
    ) in persistence
    assert (
        f"their survival is {_hu(km['localized']['surv_365d_pct'], 1)}\\%, compared with "
        f"{_hu(km['escaped_reviewed']['surv_365d_pct'], 1)}\\%"
    ) in persistence
    assert f"{_hu(km['unreviewed']['surv_365d_pct'], 1)}\\% for indicators in PRs without inline comments" in persistence


def test_within_repository_and_escape_regression_narratives(summary: dict, text: str):
    within = text.split("\\paragraph{Within-repository regression}", 1)[1].split("\\begin{table}", 1)[0]
    models = {row["outcome"]: row["terms"][0] for row in summary["within_repo"]["per_indicator"] if row.get("terms")}
    for ident in ("D7", "W1", "W3", "C1"):
        assert f"{_hu(models[f'has_{ident}']['or'], 2)} for \\texttt{{{ident}}}" in within
    assert f"$p_{{\\mathrm{{adj}}}}={_hu(models['has_C1']['p_adj'], 3)}$" in within
    assert f"multiplicity-adjusted $p$-value is {_hu(models['has_W3']['p_adj'], 2)}" in within

    escape = text.split("Escape increases with patch size", 1)[1].split("\\begin{figure}", 1)[0]
    rows = {row["feature"]: row for row in summary["regression"]["rows"]}
    reviewers = rows["n_reviewers"]
    assert (
        f"More reviewers are associated with lower odds ({_hu(reviewers['or'], 2)}, "
        f"{_hu(reviewers['ci_low'], 2)}--{_hu(reviewers['ci_high'], 2)})"
    ) in escape
    assert reviewers["ci_high"] < 1

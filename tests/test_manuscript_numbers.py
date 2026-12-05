"""Verify every quantitative claim in the IST manuscript matches results/raw/summary.json."""

from __future__ import annotations

import json
import pytest

from risk_escape.config import RAW_RESULTS_DIR, TEX_DIR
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


def test_heldout_codebook_numbers(summary: dict, text: str):
    held = summary.get("heldout_validation")
    if not held:
        pytest.skip("summary predates the held-out sample")
    n = held["n_items"]
    agree = round(n * held["codebook_precision_pct"] / 100.0)
    assert f"{agree} of {n} instances ({_hu(held['codebook_precision_pct'], 1)}\\%)" in text

    dual = held.get("dual_annotation")
    if not dual:
        pytest.skip("summary predates held-out dual annotation")
    assert "0.56" in text
    assert f"{_hu(dual['adjudicated_precision_pct'], 1)}\\%" in text
    assert f"{dual['adjudicated_n_positive']} of {n}" in text
    adj_ci = dual["adjudicated_ci95_pct"]
    assert f"{_hu(adj_ci[0], 1)}--{_hu(adj_ci[1], 1)}" in text

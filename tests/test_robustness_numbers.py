"""Verify the robustness numbers in the IST manuscript match results/raw/robustness.json."""

from __future__ import annotations

import json

import pytest

from risk_escape.config import RAW_RESULTS_DIR, TEX_DIR
from risk_escape.reporting.tables import _hu

MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
ROBUSTNESS_JSON = RAW_RESULTS_DIR / "robustness.json"

pytestmark = pytest.mark.skipif(
    not (MANUSCRIPT.exists() and ROBUSTNESS_JSON.exists()),
    reason="requires robustness.json and the IST manuscript",
)


def n(val: int) -> str:
    return f"{int(val):,}".replace(",", "{,}")


def pct(val: float, nd: int = 1) -> str:
    return _hu(val, nd)


def ci(lo: float, hi: float, nd: int = 1) -> str:
    return f"{pct(lo, nd)}--{pct(hi, nd)}"


def neg(val: float, nd: int = 1) -> str:
    """Format a signed difference as the manuscript does (math minus sign for negatives)."""
    return f"$-{pct(abs(val), nd)}$" if val < 0 else pct(val, nd)


@pytest.fixture(scope="module")
def r() -> dict:
    return json.loads(ROBUSTNESS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text() -> str:
    return MANUSCRIPT.read_text(encoding="utf-8")


def test_rebuilt_rates_match_published_summary(r: dict):
    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    assert r["rebuilt"]["agent_n"] == summary["escape_agent_d3"]["n_risky_prs"]
    assert r["rebuilt"]["human_n"] == summary["escape_human_d3"]["n_risky_prs"]
    assert r["rebuilt"]["agent_rer_pct"] == summary["escape_agent_d3"]["rer_pct"]
    assert r["rebuilt"]["human_rer_pct"] == summary["escape_human_d3"]["rer_pct"]


def test_alignment_and_file_level_rule(r: dict, text: str):
    o = r["outdated_comments"]
    assert r["outdated_comments"]["position_null_comments"] == 0
    assert f"{pct(o['made_on_earlier_commit_pct'])}\\% of inline comments on risky agent PRs were made on an earlier commit" in text
    fa, fh = o["file_level_rule"]["agent"], o["file_level_rule"]["human"]
    assert f"{pct(fa['rer_pct'])}\\% ({ci(*fa['rer_ci'])}\\%) for agent PRs" in text
    assert f"{pct(fh['rer_pct'])}\\% ({ci(*fh['rer_ci'])}\\%) for human PRs" in text
    u = o["unmoved_comments_only"]
    assert f"the {u['n_risky_reviewed']} PRs whose comments never moved give {pct(u['rer_pct'])}\\% ({ci(*u['rer_ci'])}\\%)" in text
    assert f"{n(fa['n'])} & {pct(fa['rer_pct'])} ({ci(*fa['rer_ci'])}) & {n(fh['n'])} & {pct(fh['rer_pct'])} ({ci(*fh['rer_ci'])})" in text


def test_cluster_bootstrap_and_copilot(r: dict, text: str):
    c = r["cluster_bootstrap"]
    assert f"agent {ci(*c['agent_ci'])}\\%, human {ci(*c['human_ci'])}\\%" in text
    assert f"Copilot supplies {pct(c['share_copilot_reviewed'])}\\% of reviewed agent PRs" in text
    x = c["agent_excl_copilot"]
    assert f"RER of {pct(x['rer_pct'])}\\% ({ci(*x['ci'])}\\%)" in text
    assert f"{n(x['n'])} & {pct(x['rer_pct'])} ({ci(*x['ci'])})" in text


def test_size_adjusted_comparison(r: dict, text: str):
    s = r["escape_size_adjusted"]
    assert f"median {n(s['median_loc']['agent'])} against {n(s['median_loc']['human'])} changed lines" in text
    adj, un = s["adjusted"], s["unadjusted"]
    assert f"odds ratio {pct(adj['or'], 2)}, 95\\% CI {ci(*adj['ci'], nd=2)}, against an unadjusted {pct(un['or'], 2)}, {ci(*un['ci'], nd=2)}" in text
    assert "Fourth, an exploratory comparison suggests" in text, "the size-adjusted comparison is exploratory"
    assert "it is not corrected for multiplicity" in text
    assert "(odds ratio of escape" not in text


def test_chance_by_size_and_restricted_pool(r: dict, text: str):
    for arm, label in (("agent", "Agent"), ("human", "Human")):
        o = r["size_bands"][arm]["overall"]
        res = r["chance_restricted"][arm]["overall"]
        lo, hi = o["difference_ci"]
        assert f"{label} & All lines & {n(o['n'])} & {pct(o['observed_pct'])} & {pct(o['chance_pct'])} & {neg(o['difference_pp'])} ({neg(lo)} to {neg(hi)})" in text
        lo, hi = res["difference_ci"]
        assert f"{label} & Restricted pool & {n(res['n'])} & {pct(res['observed_pct'])} & {pct(res['chance_pct'])} & {neg(res['difference_pp'])} ({neg(lo)} to {neg(hi)})" in text
        for band, b in r["size_bands"][arm]["bands"].items():
            assert f"{b['n']} & {pct(b['observed_pct'])} & {pct(b['chance_pct'])} & {neg(b['difference_pp'])} \\\\" in text
    a = r["size_bands"]["agent"]["bands"]
    assert f"rises from {pct(a['1-10']['observed_pct'])}\\% to {pct(a['>1000']['observed_pct'])}\\%" in text
    assert f"rises from {pct(a['1-10']['chance_pct'])}\\% to {pct(a['>1000']['chance_pct'])}\\%" in text
    n_below = sum(b["difference_pp"] < 0 for b in a.values())
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}[n_below]
    assert f"below chance in {word} of the five bands" in text


def test_matched_pair_analysis(r: dict, text: str):
    anyrow = next(row for row in r["matched_pairs"]["rows"] if row["id"] == "any")
    assert f"conditional odds ratio of {pct(anyrow['conditional_or'], 2)} (95\\% CI {ci(*anyrow['or_ci'], nd=2)})" in text
    assert f"in {anyrow['agent_only']} pairs only the agent PR carries an indicator, and in {anyrow['human_only']} pairs only the human PR does" in text
    w1 = next(row for row in r["matched_pairs"]["rows"] if row["id"] == "W1")
    assert f"{w1['agent_only']} against {w1['human_only']} discordant pairs, {w1['conditional_or']:.1f}, {w1['or_ci'][0]:g}--{w1['or_ci'][1]:g}" in text
    assert min(row["p_adj"] for row in r["matched_pairs"]["rows"] if "p_adj" in row) >= 0.105


def test_within_repo_checks(r: dict, text: str):
    w = r["within_repo_checks"]
    assert f"{pct(w['any']['mh_or'], 2)} ({ci(*w['any']['mh_ci'], nd=2)}) for any indicator" in text
    for key in ("D7", "W1", "W3"):
        assert f"{pct(w[key]['mh_or'], 2)} ({ci(*w[key]['mh_ci'], nd=2)})" in text
    d7 = w["D7"]
    assert f"{d7['events']} events fall in {d7['repos_with_events']} repositories" in text
    assert f"the three largest repositories hold {pct(d7['top3_repo_share_pct'])}\\% of them" in text


def test_review_funnel_and_bots(r: dict, text: str):
    f, b = r["review_funnel"]["agent"], r["bot_coverage"]
    total = f["risky_merged"]
    assert n(total) in text
    rows = (
        (f["any_human_review_event"], "Any non-author human review event"),
        (f["approved"], "Approved by a non-author human"),
        (f["inline_comment"], "Human inline comment"),
        (f["localised_comment"], "Human comment near a risky hunk"),
        (b["with_bot_inline_comment"], "Bot inline comment"),
        (b["with_bot_comment_on_risky_hunk"], "Bot comment near a risky hunk"),
        (b["with_bot_or_human_on_risky_hunk"], "Human or bot comment near a risky hunk"),
    )
    for count, label in rows:
        assert f"{label} & {n(count)} & {pct(100 * count / total)} \\\\" in text
    assert f"Review events without an inline comment account for {n(f['review_event_without_inline'])} of the {n(f['any_human_review_event'])}" in text
    neither = 100 - 100 * b["with_bot_or_human_on_risky_hunk"] / total
    assert f"in {pct(neither)}\\% neither does" in text


def test_alert_burden(r: dict, text: str):
    a = r["alert_burden"]
    assert f"would flag {pct(a['flagged_pct'])}\\% of them, with a median of one highlight (90th percentile {int(a['highlights_per_flagged_pr']['p90'])})" in text
    assert a["highlights_per_flagged_pr"]["median"] == 1


def test_provenance(r: dict, text: str):
    p = r["provenance"]
    for agent, pct_val in ((("OpenAI_Codex"), None), ("Cursor", None), ("Claude_Code", None)):
        assert p["self_review_by_agent"][agent]["self_comment_pct"] > 40
    codex = p["self_review_by_agent"]["OpenAI_Codex"]
    assert f"{codex['prs_only_self_comments']} of the {codex['prs_with_inline_comments']} Codex PRs with inline comments have only self-comments" in text
    sr = p["self_review_by_agent"]
    assert (
        f"{pct(sr['OpenAI_Codex']['self_comment_pct'], 0)}\\%, {pct(sr['Cursor']['self_comment_pct'], 0)}\\%, and {pct(sr['Claude_Code']['self_comment_pct'], 0)}\\%"
        in text
    )
    op, ad, hm = p["operator_inclusive"], p["agent_directed_comments"], p["human_arm_markers"]
    assert f"leaves the RER at {pct(op['rer_pct'])}\\%" in text
    assert f"{pct(ad['addressed_pct'])}\\% are addressed to the agent" in text
    assert f"removing them leaves {pct(ad['excluding_them']['rer_pct'])}\\%" in text
    assert f"({pct(hm['with_agent_marker_pct'])}\\%) carry an agent marker" in text
    assert f"removing these leaves {pct(hm['excluding_marked']['rer_pct'])}\\%" in text
    assert f"{n(op['n_risky_reviewed'])} & {pct(op['rer_pct'])} ({ci(*op['rer_ci'])})" in text
    assert f"{n(ad['excluding_them']['n_risky_reviewed'])} & {pct(ad['excluding_them']['rer_pct'])} ({ci(*ad['excluding_them']['rer_ci'])})" in text
    assert f"{hm['excluding_marked']['n_risky_reviewed']} & {pct(hm['excluding_marked']['rer_pct'])} ({ci(*hm['excluding_marked']['rer_ci'])})" in text


def test_persistence_by_indicator(r: dict, text: str):
    d = r["persistence_by_indicator"]["by_indicator"]
    assert f"{pct(d['D7']['surv_365d'])}\\% for \\texttt{{D7}} ({d['D7']['instances']} instances in {d['D7']['prs']} PRs)" in text
    for ind in ("W3", "C2", "D2", "D1", "W1", "C1", "D3"):
        assert f"{pct(d[ind]['surv_365d'])}\\% for \\texttt{{{ind}}}" in text
    pr = r["persistence_by_indicator"]["pr_level"]
    assert f"{pct(pr['surv_365d'])}\\% of {pr['prs']} PRs still carry at least one original instance" in text


def test_qualitative_sheet_counts(r: dict, text: str):
    q = r["qualitative_sheet"]
    assert "qualitative escape sample" in text.lower()
    assert f"{q['rows']} escaped agent PRs" in text or str(q["rows"]) in text
    assert q["by_stratum"]["RC1"] == q["by_stratum"]["RC3"] == q["by_stratum"]["RC4"] == 30
    assert q["by_stratum"]["RC2"] == 0
    scores_path = RAW_RESULTS_DIR.parent.parent / "validation" / "qualitative_escape_scores.json"
    if scores_path.exists():
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
        k = scores["cohens_kappa"]
        assert f"$\\kappa={k:.2f}" in text
        assert f"Cohen's $\\kappa$ between the two coders is {k:.2f}" in text
        adj = scores["adjudicated_counts"]
        assert f"{adj['silent_review']} \\emph{{silent review}}" in text or f"{adj['silent_review']} silent review" in text
        assert f"{adj['miss']} \\emph{{miss}}" in text
        assert f"{adj['expected_change']} \\emph{{expected change}}" in text


def test_within_repo_bootstrap_intervals(text: str):
    path = RAW_RESULTS_DIR / "within_repo_bootstrap.json"
    if not path.exists():
        pytest.skip("scripts/within_repo_bootstrap.py has not been run")
    boot = json.loads(path.read_text(encoding="utf-8"))
    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    model = {f["outcome"][4:]: f["terms"][0] for f in summary["within_repo"]["per_indicator"] if f.get("terms")}
    table = text.split("\\label{tab:within_repo}", 1)[0].rsplit("\\begin{table}", 1)[1]
    for ind, b in boot.items():
        assert pct(b["or"], 2) == pct(model[ind]["or"], 2), "bootstrap refit must reproduce the published point estimate"
        assert b["replicates"] >= 190
        assert f"{ci(*b['ci'], nd=2)} for \\texttt{{{ind}}}" in text
        row = next(ln for ln in table.splitlines() if ln.strip().startswith(f"{ind} ") and ln.count("&") == 5)
        assert f"& {ci(*b['ci'], nd=2)} &" in row, "bootstrap interval must have its own column in the within-repository table"
    d7 = boot["D7"]
    assert d7["ci"][0] < 1 < d7["ci"][1], "D7 must not be described as a clear excess"
    assert "The \\texttt{D7} and \\texttt{W1} intervals include 1" in text
    assert boot["W3"]["ci"][0] > 1
    assert "all significant after Benjamini--Hochberg correction" not in text
    assert boot["W1"]["ci"][0] < 1 < boot["W1"]["ci"][1]


def test_human_arm_review_funnel(r: dict, text: str):
    h = r["review_funnel"]["human"]
    total = h["risky_merged"]
    assert (
        f"{n(h['any_human_review_event'])} of the {n(total)} risky merged PRs ({pct(100 * h['any_human_review_event'] / total)}\\%) "
        f"have a non-author human review event, {n(h['approved'])} ({pct(100 * h['approved'] / total)}\\%) an approval, "
        f"{h['inline_comment']} ({pct(100 * h['inline_comment'] / total)}\\%) an inline comment, and "
        f"{h['localised_comment']} ({pct(100 * h['localised_comment'] / total)}\\%) a comment near a risky hunk"
    ) in text
    assert "does not store review events" not in text


def test_per_agent_chance_p_values(text: str):
    """Every per-agent statement about chance carries the simulation p-value from the summary."""
    from risk_escape.reporting.tables import _p_two_sided, tex_p

    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    groups = summary["chance_agent"]["by_group"]
    below = sum(g["difference_pp"] < 0 for g in groups.values())
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}[below]
    assert f"below chance for {word} of the six agents" in text
    cop, dev, cur, cla = (groups[k] for k in ("Copilot", "Devin", "Cursor", "Claude_Code"))
    assert cop["difference_pp"] > 0 and dev["difference_pp"] > 0
    assert f"Copilot is above chance ({neg(cop['difference_pp'])} points, {cop['n_prs']} PRs, $p < 0.001$)" in text
    assert f"Devin is {neg(dev['difference_pp'])} points above chance ({dev['n_prs']} PRs, $p = {tex_p(_p_two_sided(dev))}$)" in text
    assert f"({neg(cur['difference_pp'])}, {cur['n_prs']} PRs, $p = {tex_p(_p_two_sided(cur))}$)" in text
    assert f"({neg(cla['difference_pp'])}, {cla['n_prs']} PRs, $p = {tex_p(_p_two_sided(cla))}$)" in text
    significant = {k for k, g in groups.items() if _p_two_sided(g) < 0.05}
    assert significant == {"Copilot"}
    assert "do not differ from chance" not in text
    # The chance table reports the observed rate from the counts, as the text does.
    human = summary["chance_human"]["overall"]
    observed = pct(100 * human["observed_escaped"] / human["n_prs"])
    assert f"Human PRs & {human['n_prs']} & {observed} &" in text
    assert f"observed escape rate ({observed}\\%)" in text


def test_parity_claim_rests_on_within_repository_interval(r: dict, text: str):
    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    t = summary["within_repo"]["any_indicator"]["terms"][0]
    assert 0.7 < t["ci"][0] and t["ci"][1] < 1.4
    assert f"Its interval ({ci(*t['ci'], nd=2)}) lies inside the post-hoc range of 0.7 to 1.4" in text
    paired = next(row for row in r["matched_pairs"]["rows"] if row["id"] == "any")
    assert paired["or_ci"][0] < 0.7, "the paired interval does not support parity"
    assert "the lower bound of the paired interval lies below the range of 0.7 to 1.4" in text
    assert "It is equivalent within" not in text and "Cliff" not in text


def test_file_level_gap_and_marker_denominators(r: dict, text: str):
    out = r["outdated_comments"]
    primary = r["escape_size_adjusted"]["difference_pp"]
    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    assert pct(primary) == pct(summary["escape_agent_d3"]["rer_pct"] - summary["escape_human_d3"]["rer_pct"])
    fa, fh = out["file_level_rule"]["agent"], out["file_level_rule"]["human"]
    file_gap = fa["rer_pct"] - fh["rer_pct"]
    assert f"from {pct(primary)} to {pct(file_gap)} points" in text
    assert f"({pct(fa['rer_pct'])}\\% against {pct(fh['rer_pct'])}\\%)" in text
    assert f"{pct(fa['rer_pct'])}\\% and {pct(fh['rer_pct'])}\\% under a file-level rule" in text
    assert out is not None
    m = r["provenance"]["human_arm_markers"]
    assert (
        f"{m['with_agent_marker']} of the {n(m['human_prs'])} harvested PRs ({pct(m['with_agent_marker_pct'])}\\%) carry an agent marker"
        in text
    )
    ex = m["excluding_marked"]
    base = ex["n_risky_reviewed"] + m["risky_reviewed_with_marker"]
    assert m["risky_reviewed_with_marker"] == 11 and "Eleven of them are among the" in text
    assert f"{base} risky reviewed PRs ({pct(100 * m['risky_reviewed_with_marker'] / base)}\\%)" in text
    assert f"leaves {pct(ex['rer_pct'])}\\% of {ex['n_risky_reviewed']}" in text


def test_persistence_hazard_model_and_removal_modes(r: dict, text: str):
    inst = r["persistence_hazard"]["instance_level"]["terms"]
    assert f"is {pct(inst['localised']['hr'], 2)} (95\\% CI {ci(*inst['localised']['ci'], nd=2)})" in text
    assert f"it is {pct(inst['unreviewed']['hr'], 2)} ({ci(*inst['unreviewed']['ci'], nd=2)})" in text
    assert f"({pct(inst['log_activity']['hr'], 2)} per unit of $\\log$ commits, {ci(*inst['log_activity']['ci'], nd=2)})" in text
    assert f"({pct(inst['log_loc']['hr'], 2)} per unit of $\\log$ changed lines, {ci(*inst['log_loc']['ci'], nd=2)})" in text
    for term in ("localised", "unreviewed"):
        lo, hi = inst[term]["ci"]
        assert lo < 1 < hi, "review status must not be reported as changing the hazard of removal"
    pr = r["persistence_hazard"]["pr_level"]["terms"]
    assert f"is {pct(pr['localised']['hr'], 2)} ({ci(*pr['localised']['ci'], nd=2)})" in text
    assert f"{pct(pr['unreviewed']['hr'], 2)} ({ci(*pr['unreviewed']['ci'], nd=2)}), relative to reviewed PRs that escaped" in text

    modes = r["persistence_removal_modes"]
    assert f"Of the {n(modes['removed_instances'])} removals in the random sample, {pct(modes['file_gone_pct'])}\\%" in text
    w3, d7 = modes["by_indicator"]["W3"], modes["by_indicator"]["D7"]
    assert (
        f"Of the {n(w3['removed'])} removed \\texttt{{W3}} instances, {w3['pinned_to_sha']} were pinned to a commit SHA, "
        f"{w3['reference_dropped']} lost the reference, and {w3['file_gone']} lost the file"
    ) in text
    assert f"Of the {d7['removed']} removed \\texttt{{D7}} instances, {d7['version_changed']} changed version" in text

    ex = r["persistence_exclusion"]
    assert f"If the {ex['untraced_prs']} untraced PRs" in text
    assert f"between {pct(ex['lower_pct'])}\\% and {pct(ex['upper_pct'])}\\%" in text
    assert r["persistence_follow_up"]["censored_before_365d"] == 0


def test_robustness_appendix_states_its_post_hoc_status(text: str):
    assert "added after a methodological review" not in text
    assert "added in response to a methodological review" not in text
    assert "supplementary robustness and sensitivity analyses named in Section~\\ref{sec:definitions}" in text
    assert "sensitivity and robustness analyses and are not corrected for multiplicity" in text
    assert "Appendix~\\ref{" not in text, "\\ref to an appendix already prints 'Appendix A'"
    assert "which must be replaced before submission" not in text

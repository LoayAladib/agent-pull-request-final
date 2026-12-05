"""Deterministic export of verified elsarticle LaTeX macros and tables from summary JSON."""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from risk_escape.config import RAW_RESULTS_DIR

AGENT_SHORT = {"OpenAI_Codex": "Codex", "Google_Jules": "Jules", "Claude_Code": "Claude Code"}
_TABULAR_RE = re.compile(r"\\begin\{tabular\}\{@\{\}(?P<spec>.*?)@\{\}\}")


def _hu(val: float, nd: int = 1) -> str:
    """Format ``val`` to ``nd`` decimals, rounding half up (so 72.85 prints as 72.9, as the text does)."""
    return str(Decimal(repr(float(val))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def tex_int(val: int) -> str:
    return f"{int(val):,}".replace(",", "{,}")


def tex_pct(val: float, decimals: int = 1) -> str:
    return _hu(val, decimals)


def tex_p(val: float) -> str:
    if val < 0.001:
        return "$<$0.001"
    return _hu(val, 3) if val < 0.05 else _hu(val, 2)


def _esc_tex(s: str) -> str:
    return (
        s.replace("\\", "")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace(".env", "\\texttt{.env}")
        .replace(">=", "$\\ge$")
        .replace("<", "$<$")
    )



_CAPTION_LINE_RE = re.compile(r"^\s*\\(caption|label)\{")


def _caption_below(block: str) -> str:
    """Move \\caption and \\label lines below the table body, as the IST guide requires."""
    lines = block.split("\n")
    moved = [ln for ln in lines if _CAPTION_LINE_RE.match(ln)]
    if not moved:
        return block
    rest = [ln for ln in lines if not _CAPTION_LINE_RE.match(ln)]
    end_idx = max(i for i, ln in enumerate(rest) if re.search(r"\\end\{tabular[x]?\}", ln))
    return "\n".join(rest[: end_idx + 1] + moved + rest[end_idx + 1 :])


def _within_repo_bootstrap() -> dict:
    """Repository-bootstrap intervals per indicator, if scripts/within_repo_bootstrap.py was run."""
    path = RAW_RESULTS_DIR / "within_repo_bootstrap.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _observed_pct(block: dict) -> str:
    """Observed escape rate from the counts, so that a stored two-decimal percentage is not rounded twice."""
    return _hu(100.0 * block["observed_escaped"] / block["n_prs"], 1)


def _p_two_sided(block: dict) -> float:
    return min(1.0, 2.0 * min(block["p_fewer_escapes_than_chance"], block["p_more_escapes_than_chance"]))


def _fit_width(block: str) -> str:
    """Make a table full-width with a wrapping first text column, in small type."""
    m = _TABULAR_RE.search(block)
    if not m or "tab:per_agent" in block:
        return block if "\\small" in block else block.replace("\\centering\n", "\\centering\n\\small\n", 1)
    spec = m.group("spec")
    if spec.startswith("cl"):
        spec = "lY" + spec[2:]
    elif spec.startswith("l"):
        spec = "Y" + spec[1:]
    if spec.endswith("l"):
        spec = spec[:-1] + "L{2.6cm}"
    block = block[: m.start()] + f"\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{spec}@{{}}}}" + block[m.end():]
    block = block.replace("\\end{tabular}", "\\end{tabularx}")
    if "\\small" not in block:
        block = block.replace("\\centering\n", "\\centering\n\\small\n", 1)
    return block


def generate_latex_artifacts(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    """
    Generate deterministic LaTeX number macros (numbers.tex) and full Elsevier tables
    (tables.tex) directly from results/raw/summary.json.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    funnel = summary["funnel"]
    human_arm = summary.get("human_arm", {})
    pilot = summary["pilot"]
    cem = summary.get("cem_exact") or {}
    cem_coarse = summary.get("cem_coarsened") or {}
    cem_notask = summary.get("cem_coarsened_notask") or {}
    cem_nodocs = summary.get("cem_no_docs_agent_cfg") or {}
    esc_a = summary["escape_agent_d3"]
    esc_h = summary.get("escape_human_d3") or {}
    att = summary.get("attention_comparison") or []
    sens_delta = summary.get("escape_sensitivity_delta") or []
    sens_density = summary.get("escape_comment_density") or {}
    sens_docs = summary.get("sensitivity_no_docs_agent_cfg") or {}
    reg = summary.get("regression") or {}
    val = summary.get("validation") or {}
    pers = summary.get("persistence") or {}

    # 1. Macros file
    macros: list[str] = ["% Auto-generated from results/raw/summary.json; verified by tests/test_manuscript_numbers.py"]
    macros.append(f"\\newcommand{{\\nAgentCurated}}{{{tex_int(funnel['step0_curated'])}}}")
    macros.append(f"\\newcommand{{\\nAgentWithPatch}}{{{tex_int(funnel['step2_retrievable_diff'])}}}")
    macros.append(f"\\newcommand{{\\nAgentMerged}}{{{tex_int(funnel['step3_merged'])}}}")
    macros.append(f"\\newcommand{{\\nAgentMergedPatch}}{{{tex_int(funnel['step4_merged_with_patch'])}}}")
    macros.append(f"\\newcommand{{\\nAgentReviewedAllUser}}{{{tex_int(funnel['step5_inline_any_user'])}}}")
    macros.append(f"\\newcommand{{\\nAgentReviewedNonAuthor}}{{{tex_int(funnel['step5_inline_non_author_human'])}}}")
    macros.append(f"\\newcommand{{\\nHumanFetched}}{{{tex_int(human_arm.get('n_prs_fetched', 0))}}}")
    macros.append(f"\\newcommand{{\\nHumanRisky}}{{{tex_int(human_arm.get('n_risky_prs', 0))}}}")
    macros.append(f"\\newcommand{{\\nHumanRiskyReviewed}}{{{tex_int(human_arm.get('n_risky_with_inline_comments', 0))}}}")
    macros.append(f"\\newcommand{{\\pilotWithPatch}}{{{tex_int(pilot['n_with_patch'])}}}")
    macros.append(f"\\newcommand{{\\pilotCandPct}}{{{tex_pct(pilot['any_candidate_pct'])}}}")
    macros.append(f"\\newcommand{{\\pilotFrozenPct}}{{{tex_pct(pilot['any_frozen_pct'])}}}")
    if cem:
        macros.append(f"\\newcommand{{\\cemPairs}}{{{tex_int(cem['n_matched_pairs'])}}}")
        macros.append(f"\\newcommand{{\\cemStrata}}{{{tex_int(cem['n_matched_strata'])}}}")
        macros.append(f"\\newcommand{{\\cemLOneBefore}}{{{_hu(cem['l1_before'], 3)}}}")
        macros.append(f"\\newcommand{{\\cemLOneAfter}}{{{_hu(cem['l1_after'], 3)}}}")
    macros.append(f"\\newcommand{{\\agentRerPct}}{{{tex_pct(esc_a['rer_pct'])}}}")
    macros.append(f"\\newcommand{{\\agentRiskyPRs}}{{{tex_int(esc_a['n_risky_prs'])}}}")
    macros.append(f"\\newcommand{{\\agentAnyRevPct}}{{{tex_pct(esc_a['any_review_pct'])}}}")
    if esc_h:
        macros.append(f"\\newcommand{{\\humanRerPct}}{{{tex_pct(esc_h.get('rer_pct', 0.0))}}}")
        macros.append(f"\\newcommand{{\\humanRiskyPRs}}{{{tex_int(esc_h.get('n_risky_prs', 0))}}}")
    if val:
        macros.append(f"\\newcommand{{\\valFrozenPrec}}{{{tex_pct(val['frozen_overall']['precision_pct'])}}}")
        macros.append(f"\\newcommand{{\\valOverallPrec}}{{{tex_pct(val['overall']['precision_pct'])}}}")
    if pers and pers.get("kaplan_meier", {}).get("overall"):
        ov = pers["kaplan_meier"]["overall"]
        macros.append(f"\\newcommand{{\\persSurvNinetyPct}}{{{tex_pct(ov.get('surv_90d_pct', 0.0))}}}")
        macros.append(f"\\newcommand{{\\persClonedPRs}}{{{tex_int(pers['cloned_prs'])}}}")
    if reg:
        macros.append(f"\\newcommand{{\\regClusters}}{{{tex_int(reg.get('n_clusters', 0))}}}")

    numbers_path = out_dir / "numbers.tex"
    numbers_path.write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 2. Structured LaTeX tables
    tables: list[str] = ["% Auto-generated Elsevier tables from results/raw/summary.json"]

    # Table: Funnel
    agent_arm_n = funnel["step5_inline_non_author_human"] if summary["config"]["strict_non_author_comments"] else funnel["step5_inline_any_user"]
    h_arm_fetched = human_arm.get("n_prs_fetched", 0)
    h_arm_risky = human_arm.get("n_risky_prs", 0)
    h_arm_rev = human_arm.get("n_risky_with_inline_comments", 0)
    tables.append(
        "\n".join(
            [
                "\\begin{table}[htbp]",
                "\\caption{Subject selection funnel for agent and human cohorts.}",
                "\\label{tab:funnel}",
                "\\centering",
                "\\begin{tabular}{@{}clr@{}}",
                "\\toprule",
                "Step & Filter & PRs remaining \\\\",
                "\\midrule",
                "\\multicolumn{3}{@{}l}{\\textit{Agent-authored pull requests (AIDev v4)}} \\\\",
                f"0 & AIDev v4 curated subset & {tex_int(funnel['step0_curated'])} \\\\",
                f"1 & Six agent labels retained (Codex, Copilot, Devin, Cursor, Claude Code, Jules) & {tex_int(funnel['step1_agent_labels'])} \\\\",
                f"2 & Retrievable and parseable patch text & {tex_int(funnel['step2_retrievable_diff'])} \\\\",
                f"3 & Merged into target branch & {tex_int(funnel['step3_merged'])} \\\\",
                f"4 & Merged with retrievable patch text & {tex_int(funnel['step4_merged_with_patch'])} \\\\",
                f"5a & $\\ge 1$ inline review comment (any \\texttt{{User}} account) & {tex_int(funnel['step5_inline_any_user'])} \\\\",
                f"5b & $\\ge 1$ non-author, non-bot human inline comment (Definition~2) & {tex_int(funnel['step5_inline_non_author_human'])} \\\\",
                "\\midrule",
                "\\multicolumn{3}{@{}l}{\\textit{Human comparison arm (same-repository GitHub harvest)}} \\\\",
                f"H0--H1 & Merged human PRs with retrieved unified diff & {tex_int(h_arm_fetched)} \\\\",
                f"H2 & Risky human PRs ($\\ge 1$ frozen indicator; excl.\\ agent overlap) & {tex_int(h_arm_risky)} \\\\",
                f"H3 & Risky human PRs with non-author inline comment anchors & {tex_int(h_arm_rev)} \\\\",
                "\\midrule",
                f" & \\textbf{{Prevalence cohort (RQ1, exact 1:1 CEM matched pairs)}} & \\textbf{{{tex_int(cem.get('n_matched_pairs', 0))}}} \\\\",
                f" & \\textbf{{Escape cohort (RQ2/RQ3, strict non-author reviewed agent PRs)}} & \\textbf{{{tex_int(agent_arm_n)}}} \\\\",
                f" & \\textbf{{Human escape/attention arm (RQ2/RQ3, risky reviewed)}} & \\textbf{{{tex_int(h_arm_rev)}}} \\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ]
        )
    )

    # Table: Pilot
    p_rows = []
    for r in pilot["rows"]:
        status = "Retained" if r["retained_in_frozen"] else "Cut"
        nm = _esc_tex(r["name"])
        p_rows.append(
            f"{r['id']} & {nm} ({status}) & {tex_int(r['prs'])} & {tex_int(r['instances'])} & {_hu(r['pr_pct'], 2)} \\\\"
        )
    tables.append(
        "\n".join(
            [
                "\\begin{table}[htbp]",
                f"\\caption{{Pilot detector firing rates on {tex_int(pilot['n_sampled'])} sampled agent pull requests ({tex_int(pilot['n_with_patch'])} with patch text).}}",
                "\\label{tab:pilot}",
                "\\centering",
                "\\begin{tabular}{@{}clrrr@{}}",
                "\\toprule",
                "ID & Indicator (catalogue status) & PRs & Instances & PR \\% \\\\",
                "\\midrule",
                *p_rows,
                "\\midrule",
                f" & $\\ge 1$ candidate indicator (pre-cut, incl.\\ D6/P2) & {tex_int(pilot['any_candidate_prs'])} & --- & {_hu(pilot['any_candidate_pct'], 2)} \\\\",
                f" & $\\ge 1$ frozen indicator (10 retained; excl.\\ D4/D6/P2) & {tex_int(pilot['any_frozen_prs'])} & --- & {_hu(pilot['any_frozen_pct'], 2)} \\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ]
        )
    )

    # Table: RQ1 Exact CEM Prevalence
    if cem:
        prev_rows = []
        for r in cem["indicator_rows"]:
            nm = _esc_tex(r["name"])
            prev_rows.append(
                f"{r['id']} & {nm} & {_hu(r['agent_pct'], 2)} & {_hu(r['human_pct'], 2)} & {_hu(r['odds_ratio'], 2)} & {tex_p(r['p_adj'])} & {_hu(r['agent_pct'] - r['human_pct'], 2)} \\\\"
            )
        tables.append(
            "\n".join(
                [
                    "\\begin{table}[htbp]",
                    f"\\caption{{RQ1 matched prevalence: agent vs.\\ human pull requests (exact 1:1 CEM, $n={tex_int(cem['n_matched_pairs'])}$ pairs, {tex_int(cem['n_matched_strata'])} strata).}}",
                    "\\label{tab:prevalence}",
                    "\\centering",
                    "\\begin{tabular}{@{}clrrrrr@{}}",
                    "\\toprule",
                    "ID & Indicator & Agent \\% & Human \\% & OR & $p_{\\mathrm{adj}}$ & Diff.\\,(pp) \\\\",
                    "\\midrule",
                    *prev_rows,
                    "\\midrule",
                    f" & $\\ge 1$ frozen indicator & {_hu(cem['overall_agent_risky_pct'], 2)} & {_hu(cem['overall_human_risky_pct'], 2)} & --- & --- & --- \\\\",
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )
        )

    # Table: RQ1 Progressive Coarsening + Docs/Agent-Config Exclusion Sensitivity
    if cem_coarse:
        c_rows = []
        for r in cem_coarse["indicator_rows"]:
            nm = _esc_tex(r["name"])
            c_rows.append(
                f"{r['id']} & {nm} & {_hu(r['agent_pct'], 2)} & {_hu(r['human_pct'], 2)} & {_hu(r['odds_ratio'], 2)} & {tex_p(r['p_adj'])} & {_hu(r['agent_pct'] - r['human_pct'], 2)} \\\\"
            )
        tables.append(
            "\n".join(
                [
                    "\\begin{table}[htbp]",
                    f"\\caption{{RQ1 sensitivity under progressive CEM coarsening (quarter/coarse-size strata, $n={tex_int(cem_coarse['n_matched_pairs'])}$ pairs).}}",
                    "\\label{tab:cem_coarsened}",
                    "\\centering",
                    "\\begin{tabular}{@{}clrrrrr@{}}",
                    "\\toprule",
                    "ID & Indicator & Agent \\% & Human \\% & OR & $p_{\\mathrm{adj}}$ & Diff.\\,(pp) \\\\",
                    "\\midrule",
                    *c_rows,
                    "\\midrule",
                    f" & $\\ge 1$ frozen indicator & {_hu(cem_coarse['overall_agent_risky_pct'], 2)} & {_hu(cem_coarse['overall_human_risky_pct'], 2)} & --- & --- & --- \\\\",
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )
        )

    # Table: RQ1 matching specifications side by side
    specs = [
        ("Exact (primary; merged agent PRs)", cem),
        ("Exact, all agent PRs", summary.get("cem_exact_all_agent") or {}),
        ("Exact, excl.\\ docs/agent-config PRs", cem_nodocs),
        ("Coarsened: quarter, 3 size bins", cem_coarse),
        ("Coarsened: quarter, no task type", cem_notask),
    ]
    specs = [(lbl, s) for lbl, s in specs if s.get("n_matched_pairs")]
    if len(specs) > 1:
        s_lines = [
            "\\begin{table}[htbp]",
            "\\caption{RQ1 under alternative matching specifications. Indicators listed are those with $p_{\\mathrm{adj}} < 0.05$ (direction: $\\uparrow$ agent higher, $\\downarrow$ agent lower).}",
            "\\label{tab:cem_specs}",
            "\\centering",
            "\\small",
            "\\begin{tabular}{@{}lrrrrl@{}}",
            "\\toprule",
            "Specification & Pairs & $L_1$ after & Agent \\% & Human \\% & Significant indicators \\\\",
            "\\midrule",
        ]
        up, down = "$\\uparrow$", "$\\downarrow$"
        for lbl, s in specs:
            sig = [
                r["id"] + (up if r["agent_pct"] > r["human_pct"] else down)
                for r in s["indicator_rows"]
                if r["p_adj"] < 0.05
            ]
            s_lines.append(
                f"{lbl} & {tex_int(s['n_matched_pairs'])} & {_hu(s['l1_after'], 3)} & {_hu(s['overall_agent_risky_pct'], 2)} & {_hu(s['overall_human_risky_pct'], 2)} & {', '.join(sig) if sig else 'none'} \\\\"
            )
        s_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        tables.append("\n".join(s_lines))

    # Table: RQ2 Instance Localisation
    loc_rows = []
    for r in esc_a["indicator_rows"]:
        nm = _esc_tex(r["name"])
        loc_rows.append(
            f"{r['id']} & {nm} & {tex_int(r['instances'])} & {tex_int(r['localized'])} & {_hu(r['localized_pct'], 1)} \\\\"
        )
    tables.append(
        "\n".join(
            [
                "\\begin{table}[htbp]",
                f"\\caption{{Instance-level review localisation on merged risky agent pull requests ($n={tex_int(esc_a['n_risky_prs'])}$ risky PRs; hunk rule, $\\delta = \\pm 3$ lines).}}",
                "\\label{tab:localisation}",
                "\\centering",
                "\\begin{tabular}{@{}clrrr@{}}",
                "\\toprule",
                "ID & Indicator & Instances & Localised & Localised \\% \\\\",
                "\\midrule",
                *loc_rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ]
        )
    )

    # Table: RQ2 Attention Comparison (with full p_adj and sample counts!)
    if att:
        att_rows = []
        cat_labels = {
            "RC1": "RC1 Dependency and supply chain",
            "RC2": "RC2 Secret exposure",
            "RC3": "RC3 CI/CD permissions",
            "RC4": "RC4 Weakened controls",
        }
        for r in att:
            lbl = cat_labels.get(r["category"], r["category"])
            att_rows.append(
                f"{lbl} & {_hu(r['agent_mean'], 2)} ({tex_int(r['agent_n'])}) & {_hu(r['human_mean'], 2)} ({tex_int(r['human_n'])}) & {tex_p(r['p_adj'])} \\\\"
            )
        tables.append(
            "\n".join(
                [
                    "\\begin{table}[htbp]",
                    "\\caption{Mean attention ratio by author type and risk category (Mann--Whitney $U$ with Benjamini--Hochberg $p_{\\mathrm{adj}}$).}",
                    "\\label{tab:attention}",
                    "\\centering",
                    "\\begin{tabular}{@{}lrrr@{}}",
                    "\\toprule",
                    "Category & Agent mean ($n$) & Human mean ($n$) & $p_{\\mathrm{adj}}$ \\\\",
                    "\\midrule",
                    *att_rows,
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\end{table}",
                ]
            )
        )

    # Table: RQ3 Category & Overall RER with Wilson 95% CIs
    a_cats = {r["category"]: r for r in esc_a["category_rows"]}
    h_cats = {r["category"]: r for r in esc_h.get("category_rows", [])}
    rer_rows = []
    for cat in ("RC1", "RC2", "RC3", "RC4"):
        ar = a_cats[cat]
        hr = h_cats.get(cat, {})
        aci = ar["inst_rer_ci"]
        h_str = f"{_hu(hr['inst_rer_pct'], 1)} & {_hu(hr['inst_rer_ci'][0], 1)}--{_hu(hr['inst_rer_ci'][1], 1)}" if hr else "--- & ---"
        rer_rows.append(f"{cat} (instance-level) & {_hu(ar['inst_rer_pct'], 1)} & {_hu(aci[0], 1)}--{_hu(aci[1], 1)} & {h_str} \\\\")
    a_ov_ci = esc_a["rer_ci"]
    h_ov_str = (
        f"{_hu(esc_h['rer_pct'], 1)} & {_hu(esc_h['rer_ci'][0], 1)}--{_hu(esc_h['rer_ci'][1], 1)}"
        if esc_h
        else "--- & ---"
    )
    tables.append(
        "\n".join(
            [
                "\\begin{table}[htbp]",
                "\\caption{Review escape rate (RER) by indicator category and author type (hunk rule, $\\delta = 3$) with Wilson 95\\% confidence intervals. Instance-level rows pool instances from the same PRs and repositories, so their intervals are too narrow; the PR-level row is the primary estimate.}",
                "\\label{tab:rer}",
                "\\centering",
                "\\begin{tabular}{@{}lrrrr@{}}",
                "\\toprule",
                "Category & Agent RER (\\%) & 95\\% CI & Human RER (\\%) & 95\\% CI \\\\",
                "\\midrule",
                *rer_rows,
                "\\midrule",
                f"Overall (PR-level) & {_hu(esc_a['rer_pct'], 1)} & {_hu(a_ov_ci[0], 1)}--{_hu(a_ov_ci[1], 1)} & {h_ov_str} \\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ]
        )
    )

    # Table: Sensitivity analysis across delta, anchor mode, comment density, docs exclusion
    if sens_delta:
        s_lines = [
            "\\begin{table}[htbp]",
            "\\caption{Review escape rate sensitivity across localisation windows, comment-density strata, and scope exclusions.}",
            "\\label{tab:sensitivity}",
            "\\centering",
            "\\begin{tabular}{@{}lrrr@{}}",
            "\\toprule",
            "Analysis variant & Risky PRs & Escaped PRs & RER \\% (95\\% CI) \\\\",
            "\\midrule",
        ]
        for row in sens_delta:
            ci = row["rer_ci"]
            s_lines.append(
                f"Localisation ($\\delta = {row['delta']}$ lines, {row['mode']}) & {tex_int(row['n_risky_prs'])} & {tex_int(row['n_escaped_prs'])} & {_hu(row['rer_pct'], 1)} ({_hu(ci[0], 1)}--{_hu(ci[1], 1)}) \\\\"
            )
        if sens_density.get("subgroups"):
            s_lines.append("\\midrule")
            for sg in sens_density["subgroups"]:
                ci = sg["rer_ci"]
                lbl = _esc_tex(sg["subgroup"])
                s_lines.append(
                    f"{lbl} & {tex_int(sg['n_prs'])} & {tex_int(sg['n_escaped'])} & {_hu(sg['rer_pct'], 1)} ({_hu(ci[0], 1)}--{_hu(ci[1], 1)}) \\\\"
                )
        if sens_docs:
            s_lines.append("\\midrule")
            ci = sens_docs["rer_ci"]
            s_lines.append(
                f"Excl.\\ docs-only \\& agent-config-only PRs & {tex_int(sens_docs['n_risky_prs'])} & {tex_int(sens_docs['n_escaped_prs'])} & {_hu(sens_docs['rer_pct'], 1)} ({_hu(ci[0], 1)}--{_hu(ci[1], 1)}) \\\\"
            )
        s_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        tables.append("\n".join(s_lines))

    # Table: Clustered Logistic Regression
    if reg.get("rows"):
        reg_lines = [
            "\\begin{table}[htbp]",
            f"\\caption{{Repository-clustered logistic regression predicting PR review escape ($n={tex_int(reg['n_obs'])}$, {tex_int(reg['n_clusters'])} clusters, pseudo-$R^2 = {_hu(reg['pseudo_r2'], 3)}$).}}",
            "\\label{tab:escape}",
            "\\centering",
            "\\begin{tabular}{@{}lrrr@{}}",
            "\\toprule",
            "Covariate & OR & 95\\% CI & $p$ \\\\",
            "\\midrule",
        ]
        for r in reg["rows"]:
            reg_lines.append(
                f"{r['label']} & {_hu(r['or'], 2)} & {_hu(r['ci_low'], 2)}--{_hu(r['ci_high'], 2)} & {tex_p(r['p_value'])} \\\\"
            )
        reg_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        tables.append("\n".join(reg_lines))

    # Table: RQ4 Persistence
    if pers.get("kaplan_meier", {}).get("overall"):
        km = pers["kaplan_meier"]

        boot_ci = (pers.get("bootstrap") or {}).get("ci", {})

        def _km_row(label: str, c: dict, key: str) -> str:
            cells = [f"{c[f'surv_{d}d_pct']:.1f}" if f"surv_{d}d_pct" in c else "---" for d in (30, 90, 180, 365)]
            if key in boot_ci and cells[-1] != "---":
                lo, hi = boot_ci[key][-1]
                cells[-1] = f"{cells[-1]} ({_hu(lo, 1)}--{_hu(hi, 1)})"
            return f"{label} & {tex_int(c['n_instances'])} & {tex_int(c['n_removed'])} & {' & '.join(cells)} \\\\"

        n_random = pers.get("random_sample_prs", pers["sampled_prs"])
        n_random_cloned = pers.get("random_sample_cloned_prs", pers["cloned_prs"])
        p_lines = [
            "\\begin{table}[htbp]",
            f"\\caption{{RQ4 Kaplan--Meier survival (\\%) of merged risk indicators at 30--365 days after merge, with PR-level bootstrap 95\\% CIs at 365 days. Overall and category rows use the simple random sample ({tex_int(n_random_cloned)} of {tex_int(n_random)} PRs cloned); review-status rows add a random supplement of reviewed PRs ({tex_int(pers['cloned_prs'])} cloned PRs in total, {tex_int(pers['cloned_repos'])} repositories).}}",
            "\\label{tab:persistence}",
            "\\centering",
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            "Stratum & Instances & Removed & 30\\,d & 90\\,d & 180\\,d & 365\\,d (95\\% CI) \\\\",
            "\\midrule",
        ]
        for cat in ("RC1", "RC2", "RC3", "RC4"):
            c = km["by_category"].get(cat)
            if c:
                p_lines.append(_km_row(cat, c, cat))
        by_att = km.get("by_review_attention", {})
        if by_att:
            p_lines.append("\\midrule")
            for k, lbl in (("localized", "Localised review"), ("escaped_reviewed", "Escaped (reviewed)"), ("unreviewed", "No inline comment")):
                c = by_att.get(k)
                if c:
                    p_lines.append(_km_row(lbl, c, k))
        p_lines.extend(["\\midrule", _km_row("Overall", km["overall"], "overall"), "\\bottomrule", "\\end{tabular}", "\\end{table}"])
        tables.append("\n".join(p_lines))

    # Table: RQ2 chance baseline
    ch_a = summary.get("chance_agent") or {}
    ch_h = summary.get("chance_human") or {}
    if ch_a.get("overall"):
        def _ch_pr(label: str, block: dict) -> str:
            ci = block.get("chance_rer_95_interval", [0.0, 0.0])
            return (
                f"{label} & {tex_int(block['n_prs'])} & {_observed_pct(block)} & "
                f"{_hu(block['chance_rer_pct'], 1)} & {_hu(ci[0], 1)}--{_hu(ci[1], 1)} & {tex_p(_p_two_sided(block))} \\\\"
            )

        human_rows = {r["key"]: r for r in ch_h.get("instance_rows", [])}
        ch_lines = [
            "\\begin{table}[htbp]",
            f"\\caption{{Observed review localisation versus a chance baseline in which each PR's distinct comment locations are placed uniformly at random over its commentable diff lines (anchor rule, $\\delta = {ch_a['delta']}$, {tex_int(ch_a['n_sim'])} simulations). Upper part: share of risky reviewed PRs that escape, with the 95\\% interval of the chance distribution and a two-sided simulation $p$. Lower part: share of instances localised in agent PRs; lift is observed divided by chance.}}",
            "\\label{tab:chance}",
            "\\centering",
            "\\small",
            "\\begin{tabularx}{\\textwidth}{@{}Yrrrrr@{}}",
            "\\toprule",
            "PR-level escape & PRs & Observed \\% & Chance \\% & 95\\% interval & $p$ \\\\",
            "\\midrule",
            _ch_pr("Agent PRs", ch_a["overall"]),
        ]
        if ch_h.get("overall"):
            ch_lines.append(_ch_pr("Human PRs", ch_h["overall"]))
        ch_lines.extend(
            [
                "\\midrule",
                "Localisation by category & Instances & Observed \\% & Chance \\% & Lift & Human lift \\\\",
                "\\midrule",
            ]
        )
        for r in ch_a.get("instance_rows", []):
            if r["key"].startswith("RC"):
                lift = f"{_hu(r['lift'], 2)}" if r.get("lift") is not None else "---"
                h = human_rows.get(r["key"])
                h_lift = f"{_hu(h['lift'], 2)}" if h and h.get("lift") is not None else "---"
                ch_lines.append(
                    f"{r['key']} & {tex_int(r['instances'])} & {_hu(r['observed_localized_pct'], 1)} & {_hu(r['chance_localized_pct'], 1)} & {lift} & {h_lift} \\\\"
                )
        ch_lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}"])
        tables.append("\n".join(ch_lines))

    # Table: RQ1 within-repository model on all merged PRs
    wr = summary.get("within_repo") or {}
    if wr.get("any_indicator", {}).get("status") == "ok":
        names = {"has_any_frozen": "$\\ge 1$ frozen indicator"}
        for r in cem.get("indicator_rows", []):
            names[f"has_{r['id']}"] = f"{r['id']} {_esc_tex(r['name'])}"
        w_lines = [
            "\\begin{table}[htbp]",
            f"\\caption{{RQ1 within-repository logistic regression on merged PRs from {tex_int(wr['n_shared_repos'])} shared repositories ({tex_int(wr['n_agent_prs'])} agent, {tex_int(wr['n_human_prs'])} human PRs): adjusted odds ratio for agent authorship with repository fixed effects, size, task type, manifest/CI touch, and quarter, and repository-clustered 95\\% CIs. Per-indicator $p$-values are Benjamini--Hochberg adjusted across the ten indicators; the two any-indicator rows report unadjusted $p$. Model-based intervals can be unreliable for sparse outcomes. The bootstrap column gives 95\\% intervals from resampling repositories and refitting the model for three indicators; those for \\texttt{{D7}} and \\texttt{{W1}} include 1.}}",
            "\\label{tab:within_repo}",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{@{}lrrrrr@{}}",
            "\\toprule",
            "Outcome & PRs & Events & OR (95\\% CI) & Bootstrap & $p_{\\mathrm{adj}}$ \\\\",
            "\\midrule",
        ]
        boot = _within_repo_bootstrap()
        fits = [(None, wr["any_indicator"]), *[(None, f) for f in wr.get("per_indicator", [])]]
        if wr.get("any_indicator_total"):
            fits.insert(1, ("$\\ge 1$ indicator, repository and quarter only", wr["any_indicator_total"]))
        for override, fit in fits:
            label = override or names.get(fit["outcome"], fit["outcome"])
            if fit.get("status") != "ok" or not fit.get("terms"):
                w_lines.append(f"{label} & {tex_int(fit.get('n', 0))} & --- & too few events & --- & --- \\\\")
                continue
            t = fit["terms"][0]
            b = boot.get(str(fit["outcome"]).replace("has_", "")) if override is None else None
            b_str = f"{_hu(b['ci'][0], 2)}--{_hu(b['ci'][1], 2)}" if b else "---"
            w_lines.append(
                f"{label} & {tex_int(fit['n'])} & {tex_int(fit['n_events'])} & {_hu(t['or'], 2)} ({_hu(t['ci'][0], 2)}--{_hu(t['ci'][1], 2)}) & {b_str} & {tex_p(t.get('p_adj', t['p']))} \\\\"
            )
        w_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        tables.append("\n".join(w_lines))

    # Table: per-agent breakdown
    per_agent = summary.get("per_agent") or []
    if per_agent:
        wr_terms = {t["term"]: t for t in (wr.get("per_agent_any_indicator") or {}).get("terms", [])}
        ch_groups = ch_a.get("by_group", {})
        a_lines = [
            "\\begin{table}[htbp]",
            "\\caption{Per-agent risk prevalence and review escape. Risky \\% is unmatched; the within-repository OR compares each agent with human PRs in the same repositories; RER and chance \\% are both under the anchor rule (observed escape, and escape expected under random comment placement), so they are directly comparable; $p$ is the two-sided simulation $p$-value for their difference.}",
            "\\label{tab:per_agent}",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabularx}{\\textwidth}{@{}Yrrrrrrr@{}}",
            "\\toprule",
            "Agent & Merged & Risky\\,\\% & OR (95\\% CI) & Rev.\\ risky & RER\\,\\% & Chance\\,\\% & $p$ \\\\",
            "\\midrule",
        ]
        for r in per_agent:
            t = wr_terms.get(f"agent_{r['agent']}")
            or_str = f"{_hu(t['or'], 2)} ({_hu(t['ci'][0], 2)}--{_hu(t['ci'][1], 2)})" if t else "---"
            g = ch_groups.get(r["agent"], {})
            chance = f"{_hu(g['chance_rer_pct'], 1)}" if g else "---"
            rer = _observed_pct(g) if (g and r["risky_reviewed_prs"]) else "---"
            p_chance = tex_p(_p_two_sided(g)) if (g and "p_fewer_escapes_than_chance" in g) else "---"
            a_lines.append(
                f"{AGENT_SHORT.get(r['agent'], _esc_tex(r['agent'].replace('_', ' ')))} & {tex_int(r['merged_prs'])} & {_hu(r['risky_pct'], 1)} & {or_str} & {tex_int(r['risky_reviewed_prs'])} & {rer} & {chance} & {p_chance} \\\\"
            )
        a_lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}"])
        tables.append("\n".join(a_lines))

    # Table: Development codebook-positive rates
    if val.get("by_category"):
        v_lines = [
            "\\begin{table}[htbp]",
            f"\\caption{{Development codebook-positive rates on {tex_int(val['overall']['n'])} stratified sampled instances. Intervals describe sampled positive proportions, not independently validated detector precision.}}",
            "\\label{tab:precision}",
            "\\centering",
            "\\begin{tabular}{@{}lrrrr@{}}",
            "\\toprule",
            "Category & $n$ sampled & Codebook-positive & Positive (\\%) & 95\\% CI \\\\",
            "\\midrule",
        ]
        for r in val["by_category"]:
            ci = r["ci"]
            lbl = f"{r['category']} (cut)" if r["category"] == "RC5" else r["category"]
            v_lines.append(
                f"{lbl} & {tex_int(r['n_sampled'])} & {tex_int(r['tp'])} & {_hu(r['precision_pct'], 1)} & {_hu(ci[0], 1)}--{_hu(ci[1], 1)} \\\\"
            )
        fr = val["frozen_overall"]
        ov = val["overall"]
        v_lines.extend(
            [
                "\\midrule",
                f"Frozen (RC1--RC4) & {tex_int(fr['n'])} & {tex_int(fr['tp'])} & {_hu(fr['precision_pct'], 1)} & {_hu(fr['ci'][0], 1)}--{_hu(fr['ci'][1], 1)} \\\\",
                f"All sampled (incl.\\ RC5) & {tex_int(ov['n'])} & {tex_int(ov['tp'])} & {_hu(ov['precision_pct'], 1)} & {_hu(ov['ci'][0], 1)}--{_hu(ov['ci'][1], 1)} \\\\",
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ]
        )
        tables.append("\n".join(v_lines))

    tables = [_caption_below(tables[0]), *(_fit_width(_caption_below(t)) for t in tables[1:])]
    tables_path = out_dir / "tables.tex"
    tables_path.write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    return numbers_path, tables_path

"""Spatial comment localization, Review Escape Rate (RER), attention ratio, and sensitivity strata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from risk_escape.config import FROZEN_INDICATORS, INDICATOR_CATEGORY, INDICATOR_NAMES
from risk_escape.data.diff_parser import comment_hunk_new_range
from risk_escape.detectors.base import Detection, normalize_path
from risk_escape.matching.cem import benjamini_hochberg


@dataclass(frozen=True)
class ReviewCommentAnchor:
    pr_id: int
    author: str
    file_path: str
    hunk_start: int
    hunk_end: int
    anchor_line: int


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (proportion_pct, lower_pct, upper_pct) via Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = float(z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(float(100.0 * p), 2), round(float(100.0 * max(0.0, center - half)), 2), round(float(100.0 * min(1.0, center + half)), 2)


def build_comment_anchors(comments_df: pd.DataFrame, pr_id_col: str = "pr_id") -> dict[int, list[ReviewCommentAnchor]]:
    """Parse inline review comment diff_hunks into spatial anchors keyed by pr_id."""
    anchors_by_pr: dict[int, list[ReviewCommentAnchor]] = {}
    for row in comments_df.itertuples(index=False):
        pr_id = int(getattr(row, pr_id_col))
        path = getattr(row, "path", None)
        dh = getattr(row, "diff_hunk", None)
        if not isinstance(path, str) or not isinstance(dh, str):
            continue
        parsed = comment_hunk_new_range(dh)
        if parsed is None:
            continue
        hs, he, anchor = parsed
        author = str(getattr(row, "user", "") or "")
        anchors_by_pr.setdefault(pr_id, []).append(
            ReviewCommentAnchor(
                pr_id=pr_id,
                author=author,
                file_path=normalize_path(path),
                hunk_start=hs,
                hunk_end=he,
                anchor_line=anchor,
            )
        )
    return anchors_by_pr


def intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int, delta: int) -> bool:
    return (a_start - delta) <= b_end and (b_start - delta) <= a_end


def comment_attends_detection(
    comment: ReviewCommentAnchor,
    detection: Detection,
    delta: int = 3,
    mode: str = "hunk",
) -> bool:
    """
    Check spatial localization between a human review comment and a risk detection.

    mode='hunk': overlap between comment diff_hunk new-file range and detection hunk range +- delta.
    mode='anchor': comment's target anchor_line lies within detection hunk range +- delta.
    """
    if normalize_path(comment.file_path) != normalize_path(detection.file_path):
        return False
    if mode == "hunk":
        return intervals_overlap(
            comment.hunk_start,
            comment.hunk_end,
            detection.hunk_start,
            detection.hunk_end,
            delta,
        )
    if mode == "anchor":
        return (detection.hunk_start - delta) <= comment.anchor_line <= (detection.hunk_end + delta)
    raise ValueError(f"Unknown localization mode: {mode}")


def compute_escape_metrics(
    risky_pr_ids: Iterable[int],
    detections_by_pr: dict[int, list[Detection]],
    anchors_by_pr: dict[int, list[ReviewCommentAnchor]],
    changed_loc_by_pr: dict[int, int],
    delta: int = 3,
    mode: str = "hunk",
) -> dict:
    """
    Compute PR-level RER, any-review rate, instance localization, category escape, and attention ratios.
    """
    pr_list = sorted({int(p) for p in risky_pr_ids if detections_by_pr.get(int(p))})
    n_risky = len(pr_list)
    escaped_prs: list[int] = []
    any_review_count = 0
    pr_escape_map: dict[int, int] = {}

    inst_total: dict[str, int] = {ind: 0 for ind in FROZEN_INDICATORS}
    inst_loc: dict[str, int] = {ind: 0 for ind in FROZEN_INDICATORS}
    cat_inst_total: dict[str, int] = {f"RC{i}": 0 for i in range(1, 5)}
    cat_inst_loc: dict[str, int] = {f"RC{i}": 0 for i in range(1, 5)}
    cat_pr_total: dict[str, int] = {f"RC{i}": 0 for i in range(1, 5)}
    cat_pr_escaped: dict[str, int] = {f"RC{i}": 0 for i in range(1, 5)}

    # Per-PR category attention ratios: observed_comments_on_cat_hunks / expected_under_uniform
    cat_attention_ratios: dict[str, list[float]] = {f"RC{i}": [] for i in range(1, 5)}

    for pid in pr_list:
        dets = [d for d in detections_by_pr[pid] if d.indicator_id in FROZEN_INDICATORS]
        if not dets:
            continue
        comments = anchors_by_pr.get(pid, [])
        if comments:
            any_review_count += 1

        pr_has_localized = False
        cats_present: set[str] = set()
        cats_localized: set[str] = set()
        cat_hunks: dict[str, set[tuple[str, int, int]]] = {f"RC{i}": set() for i in range(1, 5)}

        for d in dets:
            ind = d.indicator_id
            cat = INDICATOR_CATEGORY[ind]
            cats_present.add(cat)
            cat_hunks[cat].add((normalize_path(d.file_path), d.hunk_start, d.hunk_end))
            inst_total[ind] += 1
            cat_inst_total[cat] += 1
            localized_here = any(comment_attends_detection(c, d, delta=delta, mode=mode) for c in comments)
            if localized_here:
                inst_loc[ind] += 1
                cat_inst_loc[cat] += 1
                pr_has_localized = True
                cats_localized.add(cat)

        for cat in cats_present:
            cat_pr_total[cat] += 1
            if cat not in cats_localized:
                cat_pr_escaped[cat] += 1

            # Attention ratio for PRs with comments and nonzero changed LOC
            total_comments = len(comments)
            total_loc = max(changed_loc_by_pr.get(pid, 1), 1)
            if total_comments > 0:
                hunk_spans = cat_hunks[cat]
                risk_lines = sum(max(1, he - hs + 1) for _fp, hs, he in hunk_spans)
                risk_share = min(1.0, risk_lines / total_loc)
                expected = total_comments * risk_share
                # Count unique comments touching at least one hunk of this category
                obs = 0
                for c in comments:
                    if any(
                        normalize_path(c.file_path) == fp
                        and (
                            intervals_overlap(c.hunk_start, c.hunk_end, hs, he, delta)
                            if mode == "hunk"
                            else (hs - delta) <= c.anchor_line <= (he + delta)
                        )
                        for fp, hs, he in hunk_spans
                    ):
                        obs += 1
                if expected > 0:
                    cat_attention_ratios[cat].append(obs / expected)

        escaped = 0 if pr_has_localized else 1
        pr_escape_map[pid] = escaped
        if escaped:
            escaped_prs.append(pid)

    n_escaped = len(escaped_prs)
    rer_pct, rer_lo, rer_hi = wilson_ci(n_escaped, n_risky)
    any_pct, any_lo, any_hi = wilson_ci(any_review_count, n_risky)

    indicator_rows = []
    for ind in FROZEN_INDICATORS:
        tot = inst_total[ind]
        loc = inst_loc[ind]
        loc_pct = round(100.0 * loc / tot, 2) if tot else 0.0
        esc_pct = round(100.0 - loc_pct, 2) if tot else 0.0
        indicator_rows.append(
            {
                "id": ind,
                "name": INDICATOR_NAMES.get(ind, ind),
                "instances": tot,
                "localized": loc,
                "localized_pct": loc_pct,
                "escape_pct": esc_pct,
            }
        )

    category_rows = []
    for cat in ("RC1", "RC2", "RC3", "RC4"):
        c_inst_tot = cat_inst_total[cat]
        c_inst_esc = c_inst_tot - cat_inst_loc[cat]
        inst_esc_pct, inst_lo, inst_hi = wilson_ci(c_inst_esc, c_inst_tot)
        c_pr_tot = cat_pr_total[cat]
        c_pr_esc = cat_pr_escaped[cat]
        pr_esc_pct, pr_lo, pr_hi = wilson_ci(c_pr_esc, c_pr_tot)
        ratios = cat_attention_ratios[cat]
        category_rows.append(
            {
                "category": cat,
                "pr_total": c_pr_tot,
                "pr_escaped": c_pr_esc,
                "pr_rer_pct": pr_esc_pct,
                "pr_rer_ci": [pr_lo, pr_hi],
                "inst_total": c_inst_tot,
                "inst_escaped": c_inst_esc,
                "inst_rer_pct": inst_esc_pct,
                "inst_rer_ci": [inst_lo, inst_hi],
                "mean_attention_ratio": round(float(np.mean(ratios)), 3) if ratios else 0.0,
                "median_attention_ratio": round(float(np.median(ratios)), 3) if ratios else 0.0,
                "n_attention_prs": len(ratios),
            }
        )

    return {
        "delta": delta,
        "mode": mode,
        "n_risky_prs": n_risky,
        "n_escaped_prs": n_escaped,
        "rer_pct": rer_pct,
        "rer_ci": [rer_lo, rer_hi],
        "any_review_prs": any_review_count,
        "any_review_pct": any_pct,
        "any_review_ci": [any_lo, any_hi],
        "localized_pr_pct": round(100.0 - rer_pct, 2) if n_risky else 0.0,
        "indicator_rows": indicator_rows,
        "category_rows": category_rows,
        "attention_ratios_raw": cat_attention_ratios,
        "pr_escape_map": pr_escape_map,
    }


def compare_attention_ratios(agent_escape: dict, human_escape: dict) -> list[dict]:
    """Compare agent vs. human attention ratios across RC1-RC4 using Mann-Whitney U + BH correction."""
    raw_a = agent_escape["attention_ratios_raw"]
    raw_h = human_escape["attention_ratios_raw"]
    cats = ["RC1", "RC2", "RC3", "RC4"]
    pvals: list[float] = []
    rows: list[dict] = []
    for cat in cats:
        va = raw_a.get(cat, [])
        vh = raw_h.get(cat, [])
        if len(va) >= 2 and len(vh) >= 2:
            stat = mannwhitneyu(va, vh, alternative="two-sided")
            pval = float(stat.pvalue)
        else:
            pval = 1.0
        pvals.append(pval)
        rows.append(
            {
                "category": cat,
                "agent_mean": round(float(np.mean(va)), 2) if va else 0.0,
                "agent_n": len(va),
                "human_mean": round(float(np.mean(vh)), 2) if vh else 0.0,
                "human_n": len(vh),
                "p_raw": pval,
            }
        )
    adj = benjamini_hochberg(pvals)
    for row, p_adj in zip(rows, adj):
        row["p_adj"] = round(float(p_adj), 4)
    return rows


def compute_comment_density_subgroups(
    pr_escape_map: dict[int, int],
    pr_to_repo: dict[int, str],
    repo_comment_density: dict[str, float],
) -> dict:
    """
    Evaluate RER separately in repositories with high overall comment density
    (top quartile Q4 and above-median) to bound out-of-band review explanations.
    """
    rows = []
    for pid, escaped in pr_escape_map.items():
        repo = pr_to_repo.get(pid, "")
        dens = repo_comment_density.get(repo, 0.0)
        rows.append({"pr_id": pid, "repo": repo, "escaped": escaped, "density": dens})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"median_density": 0.0, "q75_density": 0.0, "subgroups": []}

    med = float(df["density"].median())
    q75 = float(df["density"].quantile(0.75))

    def _stats(label: str, sub: pd.DataFrame) -> dict:
        n = len(sub)
        k = int(sub["escaped"].sum())
        pct, lo, hi = wilson_ci(k, n)
        return {
            "subgroup": label,
            "n_prs": n,
            "n_escaped": k,
            "n_repos": int(sub["repo"].nunique()),
            "rer_pct": pct,
            "rer_ci": [lo, hi],
        }

    return {
        "median_density": round(med, 3),
        "q75_density": round(q75, 3),
        "subgroups": [
            _stats("High density (top quartile, >= Q75)", df[df["density"] >= q75]),
            _stats("Above-median density (>= median)", df[df["density"] >= med]),
            _stats("Below-median density (< median)", df[df["density"] < med]),
        ],
    }

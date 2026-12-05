"""Chance baseline for review localization.

Null model: each distinct inline-comment location of a PR is placed uniformly at random over the
PR's commentable new-file lines (every line inside a diff hunk). A comment localizes an indicator
when it falls within the indicator's hunk widened by delta lines in the same file (anchor mode).
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

from risk_escape.analysis.escape import ReviewCommentAnchor, wilson_ci
from risk_escape.config import FROZEN_INDICATORS, INDICATOR_CATEGORY
from risk_escape.detectors.base import Detection, normalize_path

Interval = tuple[int, int]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge closed integer intervals into a sorted, non-overlapping list."""
    out: list[list[int]] = []
    for start, end in sorted((min(a, b), max(a, b)) for a, b in intervals):
        if out and start <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def overlap_length(a: list[Interval], b: list[Interval]) -> int:
    """Number of integer lines shared by two merged interval lists."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            total += hi - lo + 1
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _rate_block(observed: list[int], expected: list[float], sims: np.ndarray | None) -> dict:
    n = len(observed)
    k_obs = int(sum(observed))
    obs_pct, lo, hi = wilson_ci(k_obs, n)
    exp_pct = round(100.0 * float(np.mean(expected)), 2) if n else 0.0
    block = {
        "n_prs": n,
        "observed_escaped": k_obs,
        "observed_rer_pct": obs_pct,
        "observed_rer_ci": [lo, hi],
        "chance_rer_pct": exp_pct,
        "difference_pp": round(obs_pct - exp_pct, 2),
    }
    if sims is not None and n:
        rates = 100.0 * sims / n
        block["chance_rer_95_interval"] = [round(float(np.percentile(rates, 2.5)), 2), round(float(np.percentile(rates, 97.5)), 2)]
        block["p_fewer_escapes_than_chance"] = round(float((np.sum(sims <= k_obs) + 1) / (len(sims) + 1)), 4)
        block["p_more_escapes_than_chance"] = round(float((np.sum(sims >= k_obs) + 1) / (len(sims) + 1)), 4)
    return block


def chance_localization(
    risky_pr_ids: Iterable[int],
    detections_by_pr: Mapping[int, list[Detection]],
    anchors_by_pr: Mapping[int, list[ReviewCommentAnchor]],
    hunks_by_pr: Mapping[int, Mapping[str, list[Interval]]],
    delta: int = 3,
    n_sim: int = 10000,
    seed: int = 42,
    groups: Mapping[int, str] | None = None,
) -> dict:
    """Compare observed PR- and instance-level localization with the uniform-placement null."""
    rng = np.random.default_rng(seed)
    pr_obs: list[int] = []
    pr_exp: list[float] = []
    pr_ids: list[int] = []
    inst_obs: dict[str, list[int]] = {}
    inst_exp: dict[str, list[float]] = {}
    skipped_no_hunks = 0

    for pid in sorted({int(p) for p in risky_pr_ids}):
        dets = [d for d in detections_by_pr.get(pid, []) if d.indicator_id in FROZEN_INDICATORS]
        anchors = anchors_by_pr.get(pid, [])
        if not dets or not anchors:
            continue
        commentable = {normalize_path(f): merge_intervals(iv) for f, iv in (hunks_by_pr.get(pid) or {}).items()}
        total_lines = sum(b - a + 1 for ivs in commentable.values() for a, b in ivs)
        if total_lines <= 0:
            skipped_no_hunks += 1
            continue
        locations = {(normalize_path(c.file_path), int(c.anchor_line)) for c in anchors}
        k = len(locations)

        windows: dict[str, list[Interval]] = {}
        for d in dets:
            windows.setdefault(normalize_path(d.file_path), []).append((d.hunk_start - delta, d.hunk_end + delta))
        windows = {f: merge_intervals(iv) for f, iv in windows.items()}
        covered = sum(overlap_length(iv, commentable.get(f, [])) for f, iv in windows.items())
        q = min(1.0, covered / total_lines)

        localized = any(
            any(a <= line <= b for a, b in windows.get(f, [])) for f, line in locations
        )
        pr_obs.append(0 if localized else 1)
        pr_exp.append((1.0 - q) ** k)
        pr_ids.append(pid)

        for d in dets:
            f = normalize_path(d.file_path)
            win = [(d.hunk_start - delta, d.hunk_end + delta)]
            q_i = min(1.0, overlap_length(win, commentable.get(f, [])) / total_lines)
            hit = any(lf == f and win[0][0] <= line <= win[0][1] for lf, line in locations)
            for key in (d.indicator_id, INDICATOR_CATEGORY[d.indicator_id]):
                inst_obs.setdefault(key, []).append(1 if hit else 0)
                inst_exp.setdefault(key, []).append(1.0 - (1.0 - q_i) ** k)

    p_escape = np.array(pr_exp)
    sims = (rng.random((n_sim, len(p_escape))) < p_escape).sum(axis=1) if len(p_escape) else None
    result = {
        "delta": delta,
        "mode": "anchor",
        "n_sim": n_sim,
        "skipped_no_hunks": skipped_no_hunks,
        "overall": _rate_block(pr_obs, pr_exp, sims),
    }

    rows = []
    for key in (*FROZEN_INDICATORS, "RC1", "RC2", "RC3", "RC4"):
        obs = inst_obs.get(key, [])
        exp = inst_exp.get(key, [])
        if not obs:
            continue
        obs_pct = 100.0 * float(np.mean(obs))
        exp_pct = 100.0 * float(np.mean(exp))
        rows.append(
            {
                "key": key,
                "instances": len(obs),
                "observed_localized_pct": round(obs_pct, 2),
                "chance_localized_pct": round(exp_pct, 2),
                "lift": round(obs_pct / exp_pct, 2) if exp_pct > 0 else None,
            }
        )
    result["instance_rows"] = rows

    if groups:
        by_group = {}
        idx_by_group: dict[str, list[int]] = {}
        for i, pid in enumerate(pr_ids):
            idx_by_group.setdefault(str(groups.get(pid, "unknown")), []).append(i)
        for g, idx in sorted(idx_by_group.items()):
            sub_p = p_escape[idx]
            g_sims = (rng.random((n_sim, len(sub_p))) < sub_p).sum(axis=1)
            by_group[g] = _rate_block([pr_obs[i] for i in idx], [pr_exp[i] for i in idx], g_sims)
        result["by_group"] = by_group
    return result

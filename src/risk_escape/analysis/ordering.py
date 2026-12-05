"""Order of review comments and risk-bearing hunks within a pull request.

The main analysis takes every risky hunk from the per-commit patches of a PR and asks whether any
non-author human comment falls near it. That ignores order: a hunk added after the reviewer's last
comment, or removed again before merge, still counts as an escape.

AIDev stores no commit timestamps, so order is taken from the position of each commit in the PR's
commit list (GitHub returns commits oldest first). A comment is placed at ``original_commit_id``,
the commit it was made on. A reviewer may comment on an older commit while newer ones exist, so
this position is a lower bound on what the reviewer could see, and the number of hunks counted as
"added after the last comment" is an upper bound.
"""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd
import pyarrow.parquet as pq

from risk_escape.analysis.escape import (
    ReviewCommentAnchor,
    comment_attends_detection,
    compute_escape_metrics,
    wilson_ci,
)
from risk_escape.config import FROZEN_INDICATORS
from risk_escape.data.aidev import is_merge_commit_message, resolve_aidev_table
from risk_escape.data.diff_parser import comment_hunk_new_range, parse_patch_hunks
from risk_escape.detectors.base import normalize_path

def load_commit_rows(pr_ids: set[int]) -> dict[int, list[tuple[str, str, str, str, str]]]:
    """Rows of ``pr_commit_details`` per PR, in table order: (sha, message, filename, status, patch)."""
    pf = pq.ParquetFile(resolve_aidev_table("pr_commit_details.parquet"))
    out: dict[int, list[tuple[str, str, str, str, str]]] = {}
    cols = ["pr_id", "sha", "message", "filename", "status", "patch"]
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        df = batch.to_pandas()
        df = df[df["pr_id"].isin(pr_ids)]
        for r in df.itertuples(index=False):
            if not isinstance(r.filename, str) or not isinstance(r.sha, str):
                continue
            out.setdefault(int(r.pr_id), []).append(
                (
                    r.sha,
                    r.message if isinstance(r.message, str) else "",
                    r.filename,
                    r.status if isinstance(r.status, str) else "modified",
                    r.patch if isinstance(r.patch, str) else "",
                )
            )
    return out


def _locate(det: Any, file_commits: list[tuple[int, str, list, bool]]) -> tuple[int | None, bool, bool]:
    """Return (index of the introducing commit, removed again before merge, introduced by a merge commit)."""
    intro: int | None = None
    text: str | None = None
    from_merge = False
    for idx, status, hunks, is_merge in file_commits:
        for h in hunks:
            if h.new_start != det.hunk_start or max(h.new_start, h.new_end) != det.hunk_end:
                continue
            added = {ln.new_lineno: ln.content for ln in h.added_lines}
            if det.line_start in added or not added:
                intro, from_merge = idx, is_merge
                text = added.get(det.line_start)
                break
        if intro is not None:
            break
    if intro is None:
        return _locate_by_content(det, file_commits)
    present = True
    for idx, status, hunks, _is_merge in file_commits:
        if idx <= intro:
            continue
        if status == "removed":
            present = False
            continue
        if text is None or not text.strip():
            continue
        for h in hunks:
            if any(ln.content == text for ln in h.removed_lines):
                present = False
            if any(ln.content == text for ln in h.added_lines):
                present = True
    return intro, not present, from_merge


def _locate_by_content(det: Any, file_commits: list[tuple[int, str, list, bool]]) -> tuple[int | None, bool, bool]:
    """Place a detection taken from the net PR diff by the text of its line.

    Line numbers in the net diff differ from those in the per-commit patches, so the detection is
    matched to the earliest commit of the PR's own work that adds the same line to the same file (a
    merge commit is used only if no other commit adds it). Taking the earliest commit understates
    how many hunks were added after the last comment. A line in the net diff is present at merge by
    construction, so it is never reported as removed.
    """
    snippet = str(det.snippet).strip()
    if not snippet:
        return None, False, False
    fallback: int | None = None
    for idx, _status, hunks, is_merge in file_commits:
        if not any(ln.content.strip()[:240].strip() == snippet for h in hunks for ln in h.added_lines):
            continue
        if not is_merge:
            return idx, False, False
        if fallback is None:
            fallback = idx
    return (fallback, False, True) if fallback is not None else (None, False, False)


def _rer(ids: list[int], dets: Mapping[int, list], anchors: Mapping[int, list], loc: Mapping[int, int]) -> dict:
    m = compute_escape_metrics(ids, dict(dets), dict(anchors), dict(loc), delta=3, mode="hunk")
    return {"n": int(m["n_risky_prs"]), "n_escaped": int(m["n_escaped_prs"]), "rer_pct": m["rer_pct"], "rer_ci": m["rer_ci"]}


def analyse_time_ordering(frames: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict:
    """Escape for agent PRs when the order of comments and risky hunks is taken into account."""
    ids = [int(p) for p in ctx["agent_ids"]]
    dets_by_pr = ctx["agent_dets"]
    escape_map = ctx["agent_metrics"]["pr_escape_map"]
    loc = {int(r.pr_id): int(r.changed_loc) for r in frames["agent_cov"].itertuples(index=False)}
    commit_rows = load_commit_rows(set(ids))
    rc = frames["agent_comments"]
    rc = rc[rc["pr_id"].isin(ids) & rc["path"].notna() & rc["diff_hunk"].notna()]

    n_dets = n_located = n_after = n_removed = n_merge = 0
    comments_total = comments_mapped = 0
    mapped_ids: list[int] = []
    all_after_last_comment: list[int] = []
    dets_visible: dict[int, list] = {}
    dets_at_merge: dict[int, list] = {}
    dets_own: dict[int, list] = {}
    dets_strict: dict[int, list] = {}
    dets_net: dict[int, list] = {}
    ordered_escape: dict[int, int] = {}
    anchors_mapped: dict[int, list] = {}
    commit_counts: list[int] = []

    comments_by_pr = {int(pid): sub for pid, sub in rc.groupby("pr_id")}
    for pid in ids:
        rows = commit_rows.get(pid, [])
        order: dict[str, int] = {}
        merge_idx: set[int] = set()
        files: dict[str, list[tuple[int, str, list, bool]]] = {}
        for sha, message, filename, status, patch in rows:
            idx = order.setdefault(sha, len(order))
            is_merge = is_merge_commit_message(message)
            if is_merge:
                merge_idx.add(idx)
            files.setdefault(normalize_path(filename), []).append((idx, status, parse_patch_hunks(patch) if patch else [], is_merge))
        commit_counts.append(len(order))

        comments: list[tuple[ReviewCommentAnchor, int | None]] = []
        sub = comments_by_pr.get(pid)
        if sub is not None:
            for row in sub.itertuples(index=False):
                parsed = comment_hunk_new_range(row.diff_hunk)
                if parsed is None:
                    continue
                hs, he, anchor = parsed
                head = order.get(str(row.original_commit_id))
                comments.append((ReviewCommentAnchor(pid, str(row.user or ""), normalize_path(row.path), hs, he, anchor), head))
        comments_total += len(comments)
        comments_mapped += sum(h is not None for _c, h in comments)
        heads = [h for _c, h in comments if h is not None]

        dets = [d for d in dets_by_pr.get(pid, []) if d.indicator_id in FROZEN_INDICATORS]
        located = [(d, *_locate(d, files.get(normalize_path(d.file_path), []))) for d in dets]
        n_dets += len(dets)
        n_located += sum(intro is not None for _d, intro, _r, _m in located)
        n_removed += sum(removed for _d, _i, removed, _m in located)
        n_merge += sum(merge for _d, _i, _r, merge in located)
        if not heads or any(intro is None for _d, intro, _r, _m in located):
            continue

        mapped_ids.append(pid)
        last_head = max(heads)
        anchors_mapped[pid] = [c for c, _h in comments]
        visible = [d for d, intro, _r, _m in located if intro <= last_head]
        n_after += len(dets) - len(visible)
        if not visible:
            all_after_last_comment.append(pid)
        dets_visible[pid] = visible
        dets_at_merge[pid] = [d for d, _i, removed, _m in located if not removed]
        dets_own[pid] = [d for d, _i, _r, merge in located if not merge]
        dets_net[pid] = [d for d, _i, removed, merge in located if not removed and not merge]
        dets_strict[pid] = [d for d, intro, removed, merge in located if intro <= last_head and not removed and not merge]
        # A comment counts for a hunk only if it was made on a commit at or after the one that added the hunk.
        localised = any(
            comment_attends_detection(c, d, delta=3, mode="hunk")
            for d, intro, _r, _m in located
            for c, head in comments
            if head is None or head >= intro
        )
        ordered_escape[pid] = 0 if localised else 1

    base_dets = {pid: dets_by_pr[pid] for pid in mapped_ids}
    escaped_mapped = [pid for pid in mapped_ids if escape_map.get(pid) == 1]
    n_ord = len(ordered_escape)
    k_ord = int(sum(ordered_escape.values()))
    ord_pct, ord_lo, ord_hi = wilson_ci(k_ord, n_ord)
    located_dets = max(sum(len(v) for v in base_dets.values()), 1)
    return {
        "risky_reviewed_prs": len(ids),
        "commits_per_pr_median": float(pd.Series(commit_counts).median()),
        "commits_per_pr_max": int(max(commit_counts)),
        "prs_at_commit_cap": int(sum(c >= 30 for c in commit_counts)),
        "comments": comments_total,
        "comments_placed_pct": round(100 * comments_mapped / max(comments_total, 1), 1),
        "instances": n_dets,
        "instances_located_pct": round(100 * n_located / max(n_dets, 1), 1),
        "instances_removed_before_merge_pct": round(100 * n_removed / max(n_dets, 1), 1),
        "instances_from_merge_commits_pct": round(100 * n_merge / max(n_dets, 1), 1),
        "placed_prs": len(mapped_ids),
        "instances_added_after_last_comment_pct": round(100 * n_after / located_dets, 1),
        "baseline_on_placed_prs": _rer(mapped_ids, base_dets, anchors_mapped, loc),
        "escaped_placed_prs": len(escaped_mapped),
        "escaped_with_all_risk_after_last_comment": int(sum(pid in set(all_after_last_comment) for pid in escaped_mapped)),
        "visible_at_last_comment": _rer(mapped_ids, dets_visible, anchors_mapped, loc),
        "present_at_merge": _rer(mapped_ids, dets_at_merge, anchors_mapped, loc),
        "excluding_merge_commits": _rer(mapped_ids, dets_own, anchors_mapped, loc),
        "present_at_merge_excluding_merge_commits": _rer(mapped_ids, dets_net, anchors_mapped, loc),
        "visible_present_and_own": _rer(mapped_ids, dets_strict, anchors_mapped, loc),
        "comment_at_or_after_hunk": {"n": n_ord, "n_escaped": k_ord, "rer_pct": ord_pct, "rer_ci": [ord_lo, ord_hi]},
    }

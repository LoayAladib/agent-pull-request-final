"""Unit tests for merge-commit recognition, commit-order placement, and the persistence helpers."""

from __future__ import annotations

import pandas as pd

from risk_escape.analysis.ordering import _locate
from risk_escape.analysis.persistence_models import _person_period, exclusion_bounds
from risk_escape.data.aidev import is_merge_commit_message
from risk_escape.data.diff_parser import parse_patch_hunks
from risk_escape.detectors.base import Detection


def test_merge_commit_messages_are_recognised():
    for msg in (
        "Merge branch 'main' into copilot/fix-1",
        "Merge remote-tracking branch 'origin/main'",
        "Merge pull request #12 from org/master",
        "Merge dev into devin/1740765646-optimize",
        "merge main",
        "Merge master and resolve conflicts\n\nlong body",
    ):
        assert is_merge_commit_message(msg), msg
    for msg in ("feat: merge sort helper", "Merge duplicate helpers into one", "Fix tests\n\nMerge branch 'main' into x", None, ""):
        assert not is_merge_commit_message(msg), msg


def _det(line: int, hunk: tuple[int, int], snippet: str = "x = 1  # noqa") -> Detection:
    return Detection.make("C1", 1, "a.py", line, hunk[0], hunk[1], snippet)


def test_locate_finds_introducing_commit_and_later_removal():
    added = parse_patch_hunks("@@ -1,2 +1,3 @@\n a\n+x = 1  # noqa\n b\n")
    removed = parse_patch_hunks("@@ -1,3 +1,2 @@\n a\n-x = 1  # noqa\n b\n")
    det = _det(2, (1, 3))
    # Introduced in the second commit (index 1), still there at the end.
    intro, gone, merge = _locate(det, [(1, "modified", added, False)])
    assert (intro, gone, merge) == (1, False, False)
    # Removed again by a later commit.
    intro, gone, merge = _locate(det, [(1, "modified", added, False), (3, "modified", removed, False)])
    assert (intro, gone, merge) == (1, True, False)
    # Introduced by a merge commit.
    intro, gone, merge = _locate(det, [(2, "modified", added, True)])
    assert (intro, gone, merge) == (2, False, True)
    # No commit carries the hunk or the line.
    assert _locate(_det(9, (8, 12), "z = 3"), [(0, "modified", added, False)]) == (None, False, False)


def test_locate_places_net_diff_detection_by_line_text():
    first = parse_patch_hunks("@@ -1,2 +1,3 @@\n a\n+x = 1  # noqa\n b\n")
    other = parse_patch_hunks("@@ -1,2 +1,3 @@\n a\n+y = 2\n b\n")
    det = _det(40, (38, 44))  # line numbers from the net diff match no per-commit hunk
    # The earliest commit of the PR's own work wins over a merge commit that carries the same line.
    commits = [(0, "modified", first, True), (1, "modified", other, False), (2, "modified", first, False)]
    assert _locate(det, commits) == (2, False, False)
    assert _locate(det, [(0, "modified", first, True)]) == (0, False, True)
    assert _locate(det, [(1, "modified", other, False)]) == (None, False, False)


def test_person_period_marks_removal_in_the_right_interval():
    df = pd.DataFrame({"duration_days": [30, 180, 365, 365], "event_removed": [1, 1, 1, 0]})
    pp = _person_period(df)
    assert len(pp) == 1 + 3 + 4 + 4
    assert pp["y"].sum() == 3
    assert set(pp.loc[pp["y"] == 1, "interval"]) == {30, 180, 365}


def test_exclusion_bounds():
    b = exclusion_bounds(1000, 966, 68.1)
    assert b["untraced_prs"] == 34 and b["untraced_pct"] == 3.4
    assert b["lower_pct"] == 65.8 and b["upper_pct"] == 69.2

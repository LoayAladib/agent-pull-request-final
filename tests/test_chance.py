from __future__ import annotations

from risk_escape.analysis.chance import chance_localization, merge_intervals, overlap_length
from risk_escape.analysis.escape import ReviewCommentAnchor
from risk_escape.detectors.base import Detection


def _anchor(pid: int, path: str, line: int) -> ReviewCommentAnchor:
    return ReviewCommentAnchor(pr_id=pid, author="r", file_path=path, hunk_start=line, hunk_end=line, anchor_line=line)


def test_interval_helpers():
    assert merge_intervals([(5, 9), (1, 3), (4, 4), (20, 25)]) == [(1, 9), (20, 25)]
    assert overlap_length([(1, 10)], [(5, 6), (9, 15)]) == 4


def test_chance_probability_matches_closed_form():
    det = Detection.make("C1", 1, "a.py", 50, 50, 50, "x  # noqa")
    hunks = {1: {"a.py": [(1, 100)]}}
    anchors = {1: [_anchor(1, "a.py", 10), _anchor(1, "a.py", 90)]}
    res = chance_localization([1], {1: [det]}, anchors, hunks, delta=3, n_sim=2000)
    q = 7 / 100
    assert abs(res["overall"]["chance_rer_pct"] - round(100 * (1 - q) ** 2, 2)) < 1e-6
    assert res["overall"]["observed_escaped"] == 1


def test_targeted_reviewers_beat_chance():
    dets, anchors, hunks = {}, {}, {}
    for pid in range(1, 201):
        dets[pid] = [Detection.make("W3", pid, "ci.yml", 500, 500, 500, "uses: a/b@v1")]
        anchors[pid] = [_anchor(pid, "ci.yml", 501)]
        hunks[pid] = {"ci.yml": [(1, 1000)]}
    res = chance_localization(range(1, 201), dets, anchors, hunks, delta=3, n_sim=2000)
    assert res["overall"]["observed_rer_pct"] == 0.0
    assert res["overall"]["chance_rer_pct"] > 99.0
    assert res["overall"]["p_fewer_escapes_than_chance"] < 0.01
    w3 = next(r for r in res["instance_rows"] if r["key"] == "W3")
    assert w3["lift"] > 100


def test_duplicate_comment_locations_count_once_and_groups_reported():
    det = Detection.make("D1", 1, "package.json", 10, 10, 10, '"x": "1.0.0"')
    anchors = {1: [_anchor(1, "src/app.py", 5)] * 5}
    hunks = {1: {"package.json": [(1, 20)], "src/app.py": [(1, 80)]}}
    res = chance_localization([1], {1: [det]}, anchors, hunks, delta=0, n_sim=500, groups={1: "Codex"})
    assert abs(res["overall"]["chance_rer_pct"] - 99.0) < 1e-6
    assert "Codex" in res["by_group"]

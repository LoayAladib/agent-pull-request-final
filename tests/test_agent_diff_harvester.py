"""Agent net-diff harvester: no network; HTTP is replaced by a scripted session."""

from __future__ import annotations

import pandas as pd
import pytest

from risk_escape.data import github_agent_diffs as gad
from risk_escape.data.diff_parser import parse_unified_diff
from risk_escape.data.github_agent_diffs import (
    summarize_merged_net_diff_coverage,
    AgentDiffHarvester,
    iter_agent_net_file_diffs,
    load_harvest_coverage,
    load_net_diffs_for,
    unified_diff_from_files,
)

DIFF = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 import os
+import yaml
 print(1)
"""


class FakeResponse:
    def __init__(self, status: int, text: str = "", payload: object = None, headers: dict | None = None) -> None:
        self.status_code = status
        self.text = text
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> object:
        return self._payload


class FakeSession:
    """Answers GET requests from a dict of url -> list of responses (consumed in order)."""

    def __init__(self, script: dict[str, list[FakeResponse]]) -> None:
        self.script = script
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []

    def get(self, url: str, headers: dict | None = None, timeout: int = 0) -> FakeResponse:
        self.calls.append((url, (headers or {}).get("Accept", "")))
        queue = self.script[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def close(self) -> None:
        pass


def _prs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "html_url": [f"https://github.com/o/r/pull/{n}" for n in (10, 11, 12, 13)],
            "number": [10, 11, 12, 13],
            "repo_full_name": ["o/r"] * 4,
            "merged_at": ["2025-01-01", None, "2025-01-02", "2025-01-03"],
        }
    )


def _harvester(tmp_path, script: dict[str, list[FakeResponse]]) -> AgentDiffHarvester:
    h = AgentDiffHarvester(db_path=tmp_path / "a.sqlite", token="t")
    h.session = FakeSession(script)
    return h


def test_requires_token_from_environment(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        AgentDiffHarvester(db_path=tmp_path / "a.sqlite")


def test_refuses_forbidden_login(tmp_path) -> None:
    h = _harvester(tmp_path, {f"{gad.API_ROOT}/user": [FakeResponse(200, payload={"login": "loaygyg"})]})
    with pytest.raises(RuntimeError, match="personal account"):
        h.verify_identity()
    h.close()


def test_accepts_other_login(tmp_path) -> None:
    h = _harvester(tmp_path, {f"{gad.API_ROOT}/user": [FakeResponse(200, payload={"login": "someone"})]})
    assert h.verify_identity() == "someone"
    h.close()


def test_unified_diff_from_files_round_trips() -> None:
    files = [
        {"filename": "a.py", "status": "modified", "patch": "@@ -1,2 +1,3 @@\n x\n+y\n z"},
        {"filename": "new.yml", "status": "added", "patch": "@@ -0,0 +1 @@\n+permissions: write-all"},
        {"filename": "b.py", "previous_filename": "old.py", "status": "renamed"},
        {"filename": "gone.py", "status": "removed", "patch": "@@ -1 +0,0 @@\n-x"},
        {"filename": "image.png", "status": "added"},
    ]
    parsed = {fd.filename: fd for fd in parse_unified_diff(unified_diff_from_files(files))}
    assert set(parsed) == {"a.py", "new.yml", "b.py", "gone.py", "image.png"}
    assert parsed["new.yml"].status == "added"
    assert [ln.content for h in parsed["new.yml"].hunks for ln in h.added_lines] == ["permissions: write-all"]
    assert [ln.new_lineno for h in parsed["a.py"].hunks for ln in h.added_lines] == [2]
    assert parsed["gone.py"].status in {"removed", "deleted"}
    assert parsed["b.py"].hunks == []


def test_fetch_export_and_resume(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gad.time, "sleep", lambda s: None)
    base = f"{gad.API_ROOT}/repos/o/r/pulls"
    script = {
        f"{base}/10": [FakeResponse(200, text=DIFF)],
        f"{base}/11": [FakeResponse(404)],
        f"{base}/12": [FakeResponse(406, text="diff too large")],
        f"{base}/12/files?per_page=100&page=1": [
            FakeResponse(200, payload=[{"filename": "w.yml", "status": "added", "patch": "@@ -0,0 +1 @@\n+uses: a/b@v1"}])
        ],
        f"{base}/13": [FakeResponse(502), FakeResponse(200, text=DIFF)],
    }
    h = _harvester(tmp_path, script)
    assert h.enqueue(_prs()) == 4
    assert h.enqueue(_prs()) == 0
    assert h.fetch_pending(max_workers=1) == 3
    assert h.status_counts() == {"gone": 1, "ok_api": 2, "ok_files": 1}
    # merged PRs are fetched before unmerged ones, with the diff media type
    diff_calls = [u for u, accept in h.session.calls if accept == gad.DIFF_MEDIA_TYPE]
    assert diff_calls.index(f"{base}/11") == len(diff_calls) - 1
    # nothing left to do on a second run
    n_calls = len(h.session.calls)
    assert h.fetch_pending(max_workers=1) == 0
    assert len(h.session.calls) == n_calls

    out = h.export_parquet(tmp_path / "agent.parquet")
    h.close()
    with_diff, counts = load_harvest_coverage(out)
    assert with_diff == {1, 3, 4}
    assert counts == {"ok_api": 2, "ok_files": 1, "gone": 1}
    scanned = dict(iter_agent_net_file_diffs(out))
    assert set(scanned) == {1, 3, 4}
    assert scanned[3][0].filename == "w.yml"
    assert set(load_net_diffs_for({1, 2}, out)) == {1}


def test_summarize_merged_coverage_excludes_gone_from_denominator(tmp_path) -> None:
    path = tmp_path / "cov.parquet"
    pd.DataFrame(
        {
            "pr_id": [1, 2, 3, 4],
            "diff_status": ["ok_api", "gone", "failed", "ok_files"],
            "diff_chars": [10, 0, 0, 5],
        }
    ).to_parquet(path, index=False)
    merged = {1, 2, 3, 4}
    cov = summarize_merged_net_diff_coverage(merged, path)
    assert cov["merged_gone"] == 1
    assert cov["merged_eligible_for_fetch"] == 3
    assert cov["merged_with_net_diff"] == 2
    assert cov["merged_pending_or_failed"] == 1
    assert cov["coverage_vs_eligible_pct"] == pytest.approx(66.67, abs=0.05)


def test_rate_limit_pauses_until_reset(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 1_000.0}
    slept: list[float] = []

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(gad.time, "time", lambda: clock["now"])
    monkeypatch.setattr(gad.time, "sleep", fake_sleep)
    url = f"{gad.API_ROOT}/repos/o/r/pulls/10"
    limited = FakeResponse(403, text="API rate limit exceeded", headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1600"})
    h = _harvester(tmp_path, {url: [limited, FakeResponse(200, text=DIFF)]})
    h.enqueue(_prs().head(1))
    assert h.fetch_pending(max_workers=1) == 1
    assert slept and slept[0] == pytest.approx(605.0)
    assert h.status_counts() == {"ok_api": 1}
    h.close()


def test_permission_error_is_not_retried_as_rate_limit(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gad.time, "sleep", lambda s: None)
    url = f"{gad.API_ROOT}/repos/o/r/pulls/10"
    h = _harvester(tmp_path, {url: [FakeResponse(403, text="Repository access blocked")]})
    h.enqueue(_prs().head(1))
    assert h.fetch_pending(max_workers=1) == 0
    assert h.status_counts() == {"failed": 1}
    assert len(h.session.calls) == 1
    h.close()

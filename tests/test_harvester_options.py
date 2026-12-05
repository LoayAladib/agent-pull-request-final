from __future__ import annotations

import pytest

from risk_escape.data import github_human
from risk_escape.data.github_human import GitHubHumanHarvester, get_github_token


def test_require_env_token_refuses_keyring_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        get_github_token(require_env=True)


def test_require_env_token_uses_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", " personal-token ")
    assert get_github_token(require_env=True) == "personal-token"


def _fake_harvester(tmp_path, monkeypatch: pytest.MonkeyPatch) -> tuple[GitHubHumanHarvester, list[str]]:
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    harvester = GitHubHumanHarvester(db_path=tmp_path / "h.sqlite", require_env_token=True)
    queried: list[str] = []

    def fake_search(query_str: str, cursor: str | None = None) -> dict:
        queried.append(query_str)
        month = query_str.split("created:")[1][:7]
        nodes = [
            {
                "number": i,
                "url": f"https://github.com/o/r/pull/{month}-{i}",
                "author": {"login": "alice", "__typename": "User"},
                "headRefName": "feature",
                "body": "",
                "reviews": {"nodes": []},
                "reviewThreads": {"nodes": []},
            }
            for i in range(40)
        ]
        return {"nodes": nodes}

    monkeypatch.setattr(harvester, "_graphql_search", fake_search)
    return harvester, queried


def test_all_months_queries_every_month_and_respects_caps(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    harvester, queried = _fake_harvester(tmp_path, monkeypatch)
    months = [f"2025-0{m}" for m in range(1, 7)]
    _, prs, _ = harvester._fetch_repo_nodes_remote(
        "o/r", set(), "Python", 10, months, per_month_cap=30, target_per_repo=100, max_months=None
    )
    assert len(queried) == 4
    assert len(prs) == 100
    harvester.close()


def test_default_still_samples_three_months(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    harvester, queried = _fake_harvester(tmp_path, monkeypatch)
    months = [f"2025-0{m}" for m in range(1, 7)]
    harvester._fetch_repo_nodes_remote("o/r", set(), "Python", 10, months, per_month_cap=10, target_per_repo=100)
    assert len(queried) == 3
    harvester.close()


def test_new_status_tag_requeries_repos_done_under_old_tag(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    harvester, queried = _fake_harvester(tmp_path, monkeypatch)
    spec = [("o/r", "Python", 10, ["2025-01"])]
    harvester.collect_repos_batch(spec, set(), per_month_cap=10, target_per_repo=10, max_workers=1)
    first = len(queried)
    harvester.collect_repos_batch(spec, set(), per_month_cap=10, target_per_repo=10, max_workers=1)
    assert len(queried) == first
    harvester.collect_repos_batch(
        spec, set(), per_month_cap=30, target_per_repo=30, max_workers=1, status_tag="done_x4"
    )
    assert len(queried) == first + 1
    count = harvester.conn.execute("SELECT COUNT(*) FROM human_prs").fetchone()[0]
    assert count == 30
    harvester.close()
    assert github_human.GRAPHQL_ENDPOINT.startswith("https://")

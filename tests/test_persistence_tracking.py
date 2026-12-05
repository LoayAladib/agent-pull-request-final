from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from risk_escape.analysis.persistence import run_persistence_study
from risk_escape.detectors.base import Detection

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _commit(repo: Path, files: dict[str, str | None], when: str) -> None:
    for name, content in files.items():
        path = repo / name
        if content is None:
            path.unlink()
        else:
            path.write_text(content, encoding="utf-8")
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", when], cwd=repo, check=True, env=env)


def _det(indicator: str, category: str, path: str, metadata: dict[str, str] | None = None) -> Detection:
    return Detection(indicator, category, 1, path, 1, 1, 1, 1, "", metadata or {})


def test_tracking_records_first_checkpoint_after_removal(tmp_path: Path):
    repo = tmp_path / "cache" / "o__r"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)

    pkg = {"dependencies": {"left-pad": "^1.0.0"}}
    _commit(repo, {"package.json": json.dumps(pkg, indent=2), "app.py": "x = 1  # noqa\n", "tmp.py": "y = 2  # noqa\n"}, "2025-01-01T00:00:00Z")
    _commit(repo, {"tmp.py": None}, "2025-01-15T00:00:00Z")
    pkg["dependencies"]["left-pad"] = "1.3.0"
    _commit(repo, {"package.json": json.dumps(pkg, indent=2)}, "2025-04-10T00:00:00Z")

    sampled = pd.DataFrame(
        [
            {"id": 1, "repo_full_name": "o/r", "merged_at": "2025-01-01T12:00:00Z"},
            {"id": 2, "repo_full_name": "o/r", "merged_at": "2024-06-01T00:00:00Z"},
        ]
    )
    dets = {
        1: [
            _det("D2", "RC1", "package.json", {"package": "left-pad"}),
            _det("C1", "RC4", "app.py"),
            _det("C1", "RC4", "tmp.py"),
        ],
        2: [_det("C1", "RC4", "app.py")],
    }
    events, summary = run_persistence_study(
        sampled,
        dets,
        cutoff_iso="2026-01-31T00:00:00Z",
        clone_cache_dir=tmp_path / "cache",
        track_workers=2,
    )
    by_file = events.set_index("file_path")
    assert summary["cloned_prs"] == 1 and summary["cloned_repos"] == 1
    assert summary["failed_prs"] == 1
    assert set(events["pr_id"]) == {1}
    assert by_file.loc["package.json", "event_removed"] == 1
    assert by_file.loc["package.json", "duration_days"] == 180
    assert by_file.loc["tmp.py", "event_removed"] == 1
    assert by_file.loc["tmp.py", "duration_days"] == 30
    assert by_file.loc["app.py", "event_removed"] == 0
    assert by_file.loc["app.py", "duration_days"] == 365


def test_km_survival_at_matches_product_limit():
    from risk_escape.analysis.persistence import kaplan_meier_at_checkpoints, km_survival_at

    events = pd.DataFrame(
        {
            "pr_id": [1, 1, 2, 3, 4, 5],
            "category": ["RC1"] * 6,
            "duration_days": [30, 365, 90, 90, 180, 365],
            "event_removed": [1, 0, 1, 0, 1, 0],
        }
    )
    vec = km_survival_at(events["duration_days"].to_numpy(), events["event_removed"].to_numpy(), (30, 90, 180, 365))
    ref = kaplan_meier_at_checkpoints(events)["overall"]
    assert [round(v, 1) for v in vec] == [ref[f"surv_{d}d_pct"] for d in (30, 90, 180, 365)]


def test_cluster_bootstrap_brackets_point_estimate():
    from risk_escape.analysis.persistence import km_cluster_bootstrap

    rng = __import__("numpy").random.default_rng(0)
    rows = []
    for pr in range(200):
        status = ["localized", "escaped_reviewed", "unreviewed"][pr % 3]
        removed = int(rng.random() < 0.4)
        for _ in range(int(rng.integers(1, 6))):
            rows.append({"pr_id": pr, "category": "RC1", "review_status": status, "in_random_sample": 1,
                         "duration_days": 90 if removed else 365, "event_removed": removed})
    events = pd.DataFrame(rows)
    boot = km_cluster_bootstrap(events, n_boot=200)
    lo, hi = boot["ci"]["overall"][3]
    assert lo < 60.0 < hi
    diff = boot["review_differences"]["localized_minus_unreviewed"]
    assert diff["ci"][3][0] < diff["estimate"][3] < diff["ci"][3][1]

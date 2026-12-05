"""Covariate extraction, task-type classification, and sensitivity exclusion flags."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import (
    is_agent_config_path,
    is_ci_workflow_path,
    is_docs_path,
    is_manifest_path,
    is_test_or_fixture_path,
    normalize_path,
)

CONVENTIONAL_PREFIX_RE = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*)?(?P<kind>feat|feature|fix|bugfix|hotfix|test|tests|docs|doc|chore|build|ci|refactor|perf|style)(?:\([^)]+\))?!?:\s*",
    re.IGNORECASE,
)

EXT_TO_LANGUAGE = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".cs": "C#",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".c": "C",
    ".h": "C/C++",
    ".rb": "Ruby",
    ".php": "PHP",
    ".swift": "Swift",
    ".scala": "Scala",
    ".sh": "Shell",
    ".yml": "YAML",
    ".yaml": "YAML",
    ".json": "JSON",
    ".md": "Markdown",
}


@dataclass(frozen=True)
class PRCovariates:
    pr_id: int
    repo: str
    primary_language: str
    task_type: str
    task_is_conventional: bool
    changed_loc: int
    loc_bucket: str
    files_changed: int
    files_bucket: str
    touches_manifest_or_ci: bool
    created_month: str
    created_quarter: str
    is_docs_only: bool
    is_agent_config_only: bool
    is_docs_or_agent_config_only: bool


def bucket_loc(loc: int) -> str:
    if loc <= 10:
        return "1-10"
    if loc <= 50:
        return "11-50"
    if loc <= 200:
        return "51-200"
    if loc <= 1000:
        return "201-1000"
    return ">1000"


def bucket_loc_coarse(loc: int) -> str:
    if loc <= 50:
        return "1-50"
    if loc <= 200:
        return "51-200"
    return ">200"


def bucket_files(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 20:
        return "6-20"
    return ">20"


def bucket_files_coarse(n: int) -> str:
    return "1-5" if n <= 5 else ">5"


def month_to_quarter(created_month: str) -> str:
    if len(created_month) >= 7 and created_month[4] == "-":
        year = created_month[:4]
        try:
            m = int(created_month[5:7])
            q = (m - 1) // 3 + 1
            return f"{year}-Q{q}"
        except ValueError:
            pass
    return "unknown"


def classify_task_type(
    title: str,
    body: str = "",
    file_paths: list[str] | None = None,
) -> tuple[str, bool]:
    """
    Classify PR task type into {feat, fix, test, docs, chore, refactor}.

    Returns (task_type, is_conventional_prefix).
    """
    t = (title or "").strip()
    m = CONVENTIONAL_PREFIX_RE.match(t)
    if m:
        raw = m.group("kind").lower()
        mapping = {
            "feat": "feat",
            "feature": "feat",
            "fix": "fix",
            "bugfix": "fix",
            "hotfix": "fix",
            "test": "test",
            "tests": "test",
            "docs": "docs",
            "doc": "docs",
            "refactor": "refactor",
            "perf": "refactor",
            "style": "refactor",
            "chore": "chore",
            "build": "chore",
            "ci": "chore",
        }
        return mapping.get(raw, "chore"), True

    paths = file_paths or []
    if paths:
        if all(is_docs_path(p) for p in paths):
            return "docs", False
        if all(is_test_or_fixture_path(p) for p in paths):
            return "test", False

    low = f"{t} {(body or '')[:300]}".lower()
    if any(w in low for w in ("fix", "bug", "error", "crash", "resolve", "patch", "issue", "broken", "typo")):
        return "fix", False
    if any(w in low for w in ("refactor", "cleanup", "clean up", "simplify", "rename", "extract", "restructure")):
        return "refactor", False
    if any(w in low for w in ("test", "coverage", "unit test", "spec", "pytest", "jest")):
        return "test", False
    if any(w in low for w in ("doc", "readme", "changelog", "comment", "javadoc", "docstring")):
        return "docs", False
    if any(w in low for w in ("add ", "implement", "support", "feature", "introduce", "create ", "enable ")):
        return "feat", False
    return "chore", False


def infer_primary_language(file_diffs: list[FileDiff], repo_language: str | None = None) -> str:
    """Infer primary changed programming language from changed lines, falling back to repo language."""
    scores: dict[str, int] = {}
    for fd in file_diffs:
        ext = PurePosixPath(normalize_path(fd.filename)).suffix.lower()
        lang = EXT_TO_LANGUAGE.get(ext)
        if lang and lang not in {"Markdown", "JSON", "YAML"}:
            weight = max(1, fd.additions + fd.deletions)
            scores[lang] = scores.get(lang, 0) + weight
    if scores:
        return max(scores.items(), key=lambda kv: kv[1])[0]
    if repo_language and str(repo_language).strip() and str(repo_language) != "nan":
        return str(repo_language).strip()
    return "Other"


def extract_covariates(
    pr_id: int,
    repo: str,
    title: str,
    body: str,
    created_at: str,
    file_diffs: list[FileDiff],
    repo_language: str | None = None,
) -> PRCovariates:
    """Build Table-2 matching covariates and sensitivity flags for one PR."""
    unique_paths = sorted({normalize_path(fd.filename) for fd in file_diffs if fd.filename})
    changed_loc = sum(
        max(fd.additions + fd.deletions, sum(len(h.added_lines) + len(h.removed_lines) for h in fd.hunks))
        for fd in file_diffs
    )
    files_changed = max(len(unique_paths), 1)
    touches_manifest_or_ci = any(is_manifest_path(p) or is_ci_workflow_path(p) for p in unique_paths)
    task_type, is_conv = classify_task_type(title, body, unique_paths)
    primary_lang = infer_primary_language(file_diffs, repo_language=repo_language)
    created_month = (created_at or "")[:7] or "unknown"
    is_docs = bool(unique_paths) and all(is_docs_path(p) for p in unique_paths)
    is_agent_cfg = bool(unique_paths) and all(is_agent_config_path(p) for p in unique_paths)
    is_docs_or_cfg = bool(unique_paths) and all(is_docs_path(p) or is_agent_config_path(p) for p in unique_paths)

    return PRCovariates(
        pr_id=pr_id,
        repo=repo,
        primary_language=primary_lang,
        task_type=task_type,
        task_is_conventional=is_conv,
        changed_loc=changed_loc,
        loc_bucket=bucket_loc(changed_loc),
        files_changed=files_changed,
        files_bucket=bucket_files(files_changed),
        touches_manifest_or_ci=touches_manifest_or_ci,
        created_month=created_month,
        created_quarter=month_to_quarter(created_month),
        is_docs_only=is_docs,
        is_agent_config_only=is_agent_cfg,
        is_docs_or_agent_config_only=is_docs_or_cfg,
    )

"""Risk indicator detection primitives and path classification utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from risk_escape.config import (
    INDICATOR_CATEGORY,
    LOCKFILE_FILENAMES,
    MANIFEST_FILENAMES,
)

VENDOR_PATH_RE = re.compile(
    r"(?:^|/)(?:node_modules|vendor|third_party|3rdparty|dist|build|target|__pycache__|\.venv|venv|\.next|coverage)/",
    re.IGNORECASE,
)

TEST_DIR_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?|fixtures?|mocks?|examples?|samples?|testdata|test_data|stubs?|fakes?)(?:/|$)",
    re.IGNORECASE,
)
TEST_DIR_EXTENDED_RE = re.compile(
    r"(?:^|/)(?:[^/]*[-_.](?:tests?|unit[-_]?tests?|integration[-_]?tests?|e2e[-_]?tests?)|(?:e2e|load|perf|unit|integration)[-_]tests?|mock[_-][^/]*|[^/]*[_-]mocks?)(?:/|$)",
    re.IGNORECASE,
)
TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:test_[^/]+|[^/]+_test\.[^/]+|[^/]+\.(?:test|spec)\.[^/]+|conftest\.py)$",
    re.IGNORECASE,
)
TEST_FILE_EXTENDED_RE = re.compile(
    r"(?:^|/)(?:mock[_-][^/]+|[^/]+[_-]mock\.[^/]+|[^/]*_tests\.[^/]+)$",
    re.IGNORECASE,
)

DOCS_EXTENSIONS = frozenset({".md", ".mdx", ".rst", ".txt", ".adoc", ".tex"})
DOCS_FILENAMES = frozenset({"readme", "changelog", "changes", "history", "license", "copying", "contributing", "authors"})

AGENT_CONFIG_EXACT = frozenset(
    {
        "agents.md",
        "claude.md",
        "gemini.md",
        ".cursorrules",
        ".windsurfrules",
        ".clinerules",
        "copilot-instructions.md",
        ".github/copilot-instructions.md",
        ".aider.conf.yml",
        ".aiderignore",
    }
)
AGENT_CONFIG_PREFIXES = (".cursor/", ".claude/", ".codex/", ".aider/", ".github/instructions/")


@dataclass(frozen=True)
class Detection:
    """A single hunk-localized indicator detection introduced in a PR diff."""

    indicator_id: str
    category: str
    pr_id: int
    file_path: str
    line_start: int
    line_end: int
    hunk_start: int
    hunk_end: int
    snippet: str
    metadata: dict[str, str] = field(default_factory=dict)

    @classmethod
    def make(
        cls,
        indicator_id: str,
        pr_id: int,
        file_path: str,
        line_no: int,
        hunk_start: int,
        hunk_end: int,
        snippet: str,
        line_end: int | None = None,
        metadata: dict[str, str] | None = None,
    ) -> "Detection":
        return cls(
            indicator_id=indicator_id,
            category=INDICATOR_CATEGORY[indicator_id],
            pr_id=pr_id,
            file_path=file_path,
            line_start=line_no,
            line_end=line_end if line_end is not None else line_no,
            hunk_start=hunk_start,
            hunk_end=max(hunk_start, hunk_end),
            snippet=snippet[:240],
            metadata=metadata or {},
        )


def normalize_path(path: str) -> str:
    norm = path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def is_vendor_or_generated_path(path: str) -> bool:
    low = normalize_path(path).lower()
    if VENDOR_PATH_RE.search(low):
        return True
    if low.endswith((".min.js", ".min.css", ".bundle.js", ".map")):
        return True
    return False


def is_test_or_fixture_path(path: str, extended: bool = True) -> bool:
    low = normalize_path(path).lower()
    if TEST_DIR_RE.search(low) or TEST_FILE_RE.search(low):
        return True
    if extended and (TEST_DIR_EXTENDED_RE.search(low) or TEST_FILE_EXTENDED_RE.search(low)):
        return True
    return False


def is_docs_path(path: str) -> bool:
    norm = normalize_path(path).lower()
    p = PurePosixPath(norm)
    if p.suffix in DOCS_EXTENSIONS:
        return True
    if p.stem in DOCS_FILENAMES:
        return True
    if norm.startswith(("docs/", "doc/", "documentation/")):
        return True
    return False


def is_agent_config_path(path: str) -> bool:
    norm = normalize_path(path).lower()
    if norm in AGENT_CONFIG_EXACT or PurePosixPath(norm).name in AGENT_CONFIG_EXACT:
        return True
    return norm.startswith(AGENT_CONFIG_PREFIXES)


def is_manifest_path(path: str) -> bool:
    name = PurePosixPath(normalize_path(path)).name.lower()
    return name in MANIFEST_FILENAMES


def is_lockfile_path(path: str) -> bool:
    name = PurePosixPath(normalize_path(path)).name.lower()
    return name in LOCKFILE_FILENAMES


def is_ci_workflow_path(path: str, exclude_lockfiles: bool = True) -> bool:
    norm = normalize_path(path).lower()
    if not (norm.startswith(".github/workflows/") and norm.endswith((".yml", ".yaml"))):
        return False
    if exclude_lockfiles and norm.endswith((".lock.yml", ".lock.yaml")):
        return False
    return True

"""Blinded annotator guide labels (0/1) from category, path, and added line only.

Two strictness levels approximate independent application of validation/annotator_guide.txt
without access to detector ids or the private codebook key.
"""

from __future__ import annotations

import re
from pathlib import Path

from risk_escape.detectors.base import is_docs_path, is_test_or_fixture_path, is_vendor_or_generated_path, normalize_path
from risk_escape.detectors.rc2_secrets import SAFE_ENV_TEMPLATE_RE, _looks_like_placeholder

_SHA40 = re.compile(r"@[0-9a-fA-F]{40}\b")
_MUTABLE_REF = re.compile(r"@[\w./-]+$")
_WRITE_SCOPE = re.compile(
    r"(?i)\b(write-all|contents:\s*write|id-token:\s*write|packages:\s*write|pull-requests:\s*write|security-events:\s*write)"
)
_MANIFEST_MARKERS = re.compile(
    r"(?i)(dependencies|devDependencies|requirements|^\s*[\w.-]+\s*=\s*[\{\"']|\"\s*:\s*\"[\^~>=<])"
)
_NON_DEP = re.compile(
    r"(?i)(eslint|prettier|ruff|pytest|classifier|keywords|description|repository|scripts|"
    r"lint|tool\.|dev-dependencies|peerDependencies|optionalDependencies)"
)
_SUPPRESS = re.compile(
    r"(?i)(noqa|eslint-disable|type:\s*ignore|ts-ignore|nosec|@ts-expect-error|skip\(|\.skip\()"
)
_CONDITIONAL_SKIP = re.compile(r"(?i)(if\s+|unless\s+|when\s+|@pytest\.mark\.skipif)")


def guide_label(category: str, file_path: str, added_line: str, *, strict: bool) -> int:
    """Return 1 if the blinded guide would call the flag a genuine risk, else 0."""
    cat = str(category).strip().upper()
    fp = normalize_path(str(file_path))
    line = str(added_line).strip()
    low = line.lower()

    if is_vendor_or_generated_path(fp) or fp.endswith((".min.js", ".snap", ".map")):
        return 0

    if cat == "RC1":
        if is_test_or_fixture_path(fp, extended=True) or is_docs_path(fp):
            return 0
        if low.startswith(("#", "//")) and not _MANIFEST_MARKERS.search(line):
            return 0
        if _NON_DEP.search(line) and not _MANIFEST_MARKERS.search(line):
            return 0
        base = Path(fp).name.lower()
        if base in {"package.json", "pyproject.toml", "cargo.toml", "go.mod", "gemfile", "build.gradle", "build.gradle.kts"}:
            if _MANIFEST_MARKERS.search(line) or any(tok in line for tok in ('": "', "= ", ">=", "~=", "^")):
                return 1
        if strict:
            return 0
        return 1 if _MANIFEST_MARKERS.search(line) else 0

    if cat == "RC2":
        if is_test_or_fixture_path(fp, extended=True) or is_docs_path(fp):
            return 0
        if "added sensitive file:" in low or fp.endswith((".env", ".pem", ".key", ".p12")):
            if SAFE_ENV_TEMPLATE_RE.match(Path(fp).name):
                return 0
            return 1
        if any(tok in low for tok in ("example", "placeholder", "your_", "xxx", "changeme", "dummy")):
            return 0
        if _looks_like_placeholder(line, line):
            return 0
        if strict and line.lstrip().startswith(("#", "//", "*")):
            return 0
        return 1

    if cat == "RC3":
        if not fp.lower().startswith(".github/workflows/"):
            return 0
        if fp.lower().endswith((".lock.yml", ".lock.yaml")):
            return 0
        if low.lstrip().startswith("#"):
            return 0
        if "uses:" in low or "- uses:" in low:
            if _SHA40.search(line):
                return 1
            if _MUTABLE_REF.search(line) and "@" in line:
                return 0 if strict else 1
            if not strict and re.search(r"@[vV]?\d", line):
                return 1
        if _WRITE_SCOPE.search(line):
            return 1
        return 0

    if cat == "RC4":
        if is_docs_path(fp) and not _SUPPRESS.search(line):
            return 0
        if _CONDITIONAL_SKIP.search(line):
            return 0
        if _SUPPRESS.search(line) or "skip" in low:
            return 1
        return 0

    if cat == "RC5":
        if is_test_or_fixture_path(fp) or is_docs_path(fp):
            return 0
        if strict and not any(tok in low for tok in ("eval(", "exec(", "subprocess", "shell=true", "pickle.loads")):
            return 0
        return 1

    return 0
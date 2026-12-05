"""Unified diff and patch parser preserving hunk and new-file line coordinates."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? \+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<old>.+?) b/(?P<new>.+)$")


@dataclass(frozen=True)
class DiffLine:
    """Single line inside a unified diff hunk."""

    kind: str  # '+', '-', ' '
    content: str
    old_lineno: int | None
    new_lineno: int | None


@dataclass
class DiffHunk:
    """A single @@ ... @@ hunk with resolved line ranges."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def new_end(self) -> int:
        if self.new_count == 0:
            return self.new_start
        return self.new_start + self.new_count - 1

    @property
    def added_lines(self) -> list[DiffLine]:
        return [ln for ln in self.lines if ln.kind == "+"]

    @property
    def removed_lines(self) -> list[DiffLine]:
        return [ln for ln in self.lines if ln.kind == "-"]


@dataclass
class FileDiff:
    """Parsed diff for a single file within a PR or commit."""

    filename: str
    status: str = "modified"
    hunks: list[DiffHunk] = field(default_factory=list)
    additions: int = 0
    deletions: int = 0

    @property
    def is_added_file(self) -> bool:
        return self.status == "added"

    @property
    def is_removed_file(self) -> bool:
        return self.status == "removed"


def parse_patch_hunks(patch_text: str) -> list[DiffHunk]:
    """Parse hunk-only patch text (as stored in AIDev pr_commit_details.patch)."""
    if not patch_text:
        return []

    hunks: list[DiffHunk] = []
    current: DiffHunk | None = None
    old_line = 0
    new_line = 0

    for raw_line in patch_text.splitlines():
        m = HUNK_HEADER_RE.match(raw_line)
        if m:
            old_start = int(m.group("old_start"))
            old_count = int(m.group("old_count") or "1")
            new_start = int(m.group("new_start"))
            new_count = int(m.group("new_count") or "1")
            current = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=raw_line,
            )
            hunks.append(current)
            old_line = old_start
            new_line = new_start
            continue

        if current is None:
            continue

        if raw_line.startswith("+"):
            current.lines.append(
                DiffLine(kind="+", content=raw_line[1:], old_lineno=None, new_lineno=new_line)
            )
            new_line += 1
        elif raw_line.startswith("-"):
            current.lines.append(
                DiffLine(kind="-", content=raw_line[1:], old_lineno=old_line, new_lineno=None)
            )
            old_line += 1
        elif raw_line.startswith("\\"):
            # "\ No newline at end of file"
            continue
        else:
            content = raw_line[1:] if raw_line.startswith(" ") else raw_line
            current.lines.append(
                DiffLine(kind=" ", content=content, old_lineno=old_line, new_lineno=new_line)
            )
            old_line += 1
            new_line += 1

    return hunks


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a full git unified diff (e.g. GitHub .diff fallback) into FileDiff objects."""
    if not diff_text:
        return []

    files: list[FileDiff] = []
    current_file: str | None = None
    current_status = "modified"
    patch_lines: list[str] = []
    in_hunk = False

    def flush() -> None:
        nonlocal current_file, current_status, patch_lines, in_hunk
        if current_file is not None:
            hunks = parse_patch_hunks("\n".join(patch_lines))
            adds = sum(len(h.added_lines) for h in hunks)
            dels = sum(len(h.removed_lines) for h in hunks)
            files.append(
                FileDiff(
                    filename=current_file,
                    status=current_status,
                    hunks=hunks,
                    additions=adds,
                    deletions=dels,
                )
            )
        current_file = None
        current_status = "modified"
        patch_lines = []
        in_hunk = False

    for line in diff_text.splitlines():
        m = DIFF_GIT_RE.match(line)
        if m:
            flush()
            current_file = m.group("new")
            continue

        if current_file is None:
            continue

        if not in_hunk:
            if line.startswith("new file mode"):
                current_status = "added"
                continue
            if line.startswith("deleted file mode"):
                current_status = "removed"
                continue
            if line.startswith("rename to "):
                current_status = "renamed"
                current_file = line[len("rename to ") :].strip()
                continue
            if line.startswith("--- ") or line.startswith("+++ ") or line.startswith("index "):
                if line.startswith("+++ b/"):
                    current_file = line[len("+++ b/") :].strip()
                continue

        if HUNK_HEADER_RE.match(line):
            in_hunk = True
            patch_lines.append(line)
        elif in_hunk:
            patch_lines.append(line)

    flush()
    return files


def comment_hunk_new_range(diff_hunk: str) -> tuple[int, int, int] | None:
    """
    Extract new-file line range from a GitHub review comment diff_hunk.

    Returns (hunk_start, hunk_end, anchor_line) where [hunk_start, hunk_end]
    comes from the @@ header (Definition 3) and anchor_line is the final
    new-file (or last context/added) line reached in the snippet.
    """
    if not diff_hunk:
        return None
    hunks = parse_patch_hunks(diff_hunk)
    if not hunks:
        return None
    first = hunks[0]
    hunk_start = first.new_start
    hunk_end = max(first.new_start, first.new_end)
    last_hunk = hunks[-1]
    new_lines = [ln.new_lineno for ln in last_hunk.lines if ln.new_lineno is not None]
    anchor_line = new_lines[-1] if new_lines else hunk_end
    return hunk_start, hunk_end, anchor_line

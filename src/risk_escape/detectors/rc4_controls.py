"""RC4: Weakened security and quality control detectors (C1, C2)."""

from __future__ import annotations

import re

from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import Detection, is_docs_path, is_vendor_or_generated_path

C1_SUPPRESSION_RE = re.compile(
    r"(?:#\s*noqa\b|#\s*nosec\b|\beslint-disable(?:-next-line|-line)?\b|@SuppressWarnings\b|//\s*nolint\b|/\*\s*nolint\b|#\s*type:\s*ignore\b|//\s*@ts-(?:ignore|expect-error|nocheck)\b|#\s*pylint:\s*disable=|#\[allow\([^)]*\)\]|//\s*nosemgrep\b|#\s*nosemgrep\b)",
    re.IGNORECASE,
)

C2_TEST_SKIP_RE = re.compile(
    r"(?:@pytest\.mark\.skip(?:if)?\b|\bpytest\.skip\s*\(|@unittest\.skip(?:If|Unless)?\b|\b(?:it|describe|test)\.skip\s*\(|\bx(?:it|describe|test)\s*\(|@(?:Disabled|Ignore)\b|\bt\.Skip(?:Now|f)?\s*\(|#\[ignore(?:\s*=|\s*\])|\bSkipTest\b|\bxit\s*\()",
)


def detect_rc4_for_pr(pr_id: int, file_diffs: list[FileDiff]) -> list[Detection]:
    """Detect RC4 static-analysis suppressions (C1) and skipped/disabled tests (C2)."""
    detections: list[Detection] = []

    for fd in file_diffs:
        if is_vendor_or_generated_path(fd.filename) or is_docs_path(fd.filename):
            continue

        removed_lines = {ln.content.strip() for h in fd.hunks for ln in h.removed_lines}

        for h in fd.hunks:
            for ln in h.added_lines:
                text = ln.content
                stripped = text.strip()
                if not stripped or stripped in removed_lines:
                    continue

                m1 = C1_SUPPRESSION_RE.search(text)
                if m1:
                    detections.append(
                        Detection.make(
                            "C1",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                            metadata={"token": m1.group(0).strip()},
                        )
                    )

                m2 = C2_TEST_SKIP_RE.search(text)
                if m2:
                    detections.append(
                        Detection.make(
                            "C2",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                            metadata={"token": m2.group(0).strip()},
                        )
                    )

    return detections

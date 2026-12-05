"""RC5: Insecure code pattern candidate detector (P2, evaluated in pilot & validation then cut)."""

from __future__ import annotations

import re

from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import Detection, is_docs_path, is_vendor_or_generated_path

P2_DANGEROUS_SINK_RE = re.compile(
    r"(?:\beval\s*\(|\bexec\s*\(|pickle\.loads?\s*\(|yaml\.load\s*\([^)]*\)|\bshell\s*=\s*True\b|child_process\.exec\s*\(|new\s+Function\s*\()"
)


def detect_rc5_for_pr(pr_id: int, file_diffs: list[FileDiff]) -> list[Detection]:
    """Detect RC5 candidate dangerous sinks (P2) for pilot gate & precision ablation."""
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
                if P2_DANGEROUS_SINK_RE.search(text):
                    detections.append(
                        Detection.make(
                            "P2",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                        )
                    )
    return detections

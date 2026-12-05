"""RC3: CI/CD and workflow permissions detectors (W1, W3)."""

from __future__ import annotations

import re

from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import Detection, is_ci_workflow_path, is_vendor_or_generated_path

USES_ACTION_RE = re.compile(r"^\s*(?:-\s*)?uses:\s*['\"]?(?P<ref>[^'\"#\s]+)['\"]?")
SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
WRITE_ALL_RE = re.compile(r"^\s*permissions:\s*write-all\b", re.IGNORECASE)
WRITE_SCOPE_RE = re.compile(
    r"^\s*(?P<scope>actions|checks|contents|deployments|id-token|issues|packages|pages|pull-requests|repository-projects|security-events|statuses)\s*:\s*write\b",
    re.IGNORECASE,
)


def detect_rc3_for_pr(
    pr_id: int,
    file_diffs: list[FileDiff],
    exclude_lockfiles: bool = True,
) -> list[Detection]:
    """Detect RC3 workflow permission broadening (W1) and mutable action tags (W3)."""
    detections: list[Detection] = []

    for fd in file_diffs:
        if is_vendor_or_generated_path(fd.filename) or not is_ci_workflow_path(
            fd.filename, exclude_lockfiles=exclude_lockfiles
        ):
            continue

        removed_lines = {ln.content.strip() for h in fd.hunks for ln in h.removed_lines}
        removed_write_scopes = set()
        for rem in removed_lines:
            m_rem = WRITE_SCOPE_RE.match(rem)
            if m_rem:
                removed_write_scopes.add(m_rem.group("scope").lower())

        for h in fd.hunks:
            for ln in h.added_lines:
                text = ln.content
                stripped = text.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                # W1: Workflow permissions broadened
                if WRITE_ALL_RE.match(text) and stripped not in removed_lines:
                    detections.append(
                        Detection.make(
                            "W1",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                            metadata={"scope": "write-all"},
                        )
                    )
                else:
                    mw = WRITE_SCOPE_RE.match(text)
                    if mw:
                        scope = mw.group("scope").lower()
                        if scope not in removed_write_scopes:
                            detections.append(
                                Detection.make(
                                    "W1",
                                    pr_id,
                                    fd.filename,
                                    ln.new_lineno or h.new_start,
                                    h.new_start,
                                    h.new_end,
                                    stripped,
                                    metadata={"scope": scope},
                                )
                            )

                # W3: Third-party action referenced by mutable tag/branch instead of 40-char SHA
                mu = USES_ACTION_RE.match(text)
                if mu:
                    ref = mu.group("ref")
                    if stripped in removed_lines:
                        continue
                    if ref.startswith("./") or ref.startswith(".github/"):
                        continue
                    if ref.startswith("docker://"):
                        if "@sha256:" in ref:
                            continue
                    elif "@" in ref:
                        _action, version = ref.rsplit("@", 1)
                        if SHA40_RE.match(version):
                            continue
                    detections.append(
                        Detection.make(
                            "W3",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                            metadata={"action_ref": ref},
                        )
                    )

    return detections

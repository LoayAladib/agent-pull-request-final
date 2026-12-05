"""Unified detector runner supporting frozen and candidate indicator sets."""

from __future__ import annotations

from risk_escape.config import FROZEN_INDICATORS, PipelineConfig
from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import Detection
from risk_escape.detectors.rc1_deps import ExternalLookupCache, detect_rc1_for_pr
from risk_escape.detectors.rc2_secrets import detect_rc2_for_pr
from risk_escape.detectors.rc3_cicd import detect_rc3_for_pr
from risk_escape.detectors.rc4_controls import detect_rc4_for_pr
from risk_escape.detectors.rc5_patterns import detect_rc5_for_pr


def scan_pr_diffs(
    pr_id: int,
    file_diffs: list[FileDiff],
    pr_created_at: str = "",
    cache: ExternalLookupCache | None = None,
    config: PipelineConfig | None = None,
    include_candidates: bool = False,
) -> list[Detection]:
    """Run all enabled detectors on a PR's file diffs and deduplicate identical hits."""
    cfg = config or PipelineConfig()
    hits: list[Detection] = []
    hits.extend(
        detect_rc1_for_pr(
            pr_id=pr_id,
            file_diffs=file_diffs,
            pr_created_at=pr_created_at,
            cache=cache,
            allow_network_registry=cfg.enable_network_registry_lookup,
            allow_network_osv=cfg.enable_network_osv_lookup,
            include_candidates=include_candidates,
            hardened=cfg.hardened_rc1_parsers,
        )
    )
    hits.extend(
        detect_rc2_for_pr(
            pr_id=pr_id,
            file_diffs=file_diffs,
            hardened=cfg.hardened_rc2_secrets,
            extended_test_paths=cfg.hardened_test_paths,
        )
    )
    hits.extend(
        detect_rc3_for_pr(
            pr_id=pr_id,
            file_diffs=file_diffs,
            exclude_lockfiles=cfg.exclude_workflow_lockfiles,
        )
    )
    hits.extend(detect_rc4_for_pr(pr_id=pr_id, file_diffs=file_diffs))
    if include_candidates:
        hits.extend(detect_rc5_for_pr(pr_id=pr_id, file_diffs=file_diffs))

    if not include_candidates:
        frozen_set = set(FROZEN_INDICATORS)
        hits = [d for d in hits if d.indicator_id in frozen_set]

    # Deduplicate across multi-commit patches by (indicator, file, line, snippet)
    deduped: list[Detection] = []
    seen: set[tuple[str, str, int, str]] = set()
    for d in hits:
        key = (d.indicator_id, d.file_path, d.line_start, d.snippet)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(d)
    return deduped

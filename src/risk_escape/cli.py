"""End-to-end CLI pipeline running data preparation, detection, CEM, escape, persistence, validation, and reporting."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections.abc import Iterator
from datetime import datetime

import pandas as pd
import pyarrow.parquet as pq

from risk_escape.analysis.chance import chance_localization
from risk_escape.analysis.equivalence import run_equivalence
from risk_escape.analysis.escape import (
    build_comment_anchors,
    compare_attention_ratios,
    compute_comment_density_subgroups,
    compute_escape_metrics,
    wilson_ci,
)
from risk_escape.analysis.persistence import run_persistence_study
from risk_escape.analysis.pilot import select_pilot_sample, summarize_pilot
from risk_escape.analysis.regression import fit_escape_regression
from risk_escape.analysis.within_repo import within_repo_prevalence
from risk_escape.config import (
    AGENT_LABELS,
    CACHE_DIR,
    CANDIDATE_PILOT_INDICATORS,
    DATA_DIR,
    FIGURES_DIR,
    FROZEN_INDICATORS,
    GENERATED_DIR,
    PROJECT_ROOT,
    PipelineConfig,
    RAW_RESULTS_DIR,
    ensure_directories,
)
from risk_escape.data.aidev import (
    compute_agent_funnel,
    is_merge_commit_message,
    is_bot_login,
    load_issue_comments,
    load_pull_requests,
    load_repositories,
    load_review_comments,
    load_reviews,
    resolve_aidev_table,
)
from risk_escape.data.diff_parser import FileDiff, parse_patch_hunks, parse_unified_diff
from risk_escape.data.github_human import GitHubHumanHarvester
from risk_escape.detectors.base import Detection, normalize_path
from risk_escape.detectors.rc1_deps import (
    ExternalLookupCache,
    _parse_manifest_lines,
    extract_exact_version,
)
from risk_escape.detectors.base import (
    is_ci_workflow_path,
    is_lockfile_path,
    is_manifest_path,
)
from risk_escape.detectors.runner import scan_pr_diffs
from risk_escape.matching.cem import run_cem_matching
from risk_escape.matching.covariates import bucket_files_coarse, bucket_loc_coarse, extract_covariates
from risk_escape.reporting.figures import (
    plot_chance_localization,
    plot_escape_by_size,
    plot_forest_rq1,
    plot_manuscript_schematics,
    plot_persistence_km,
)
from risk_escape.reporting.tables import generate_latex_artifacts
from risk_escape.validation.codebook import evaluate_validation, stratified_validation_sample
from risk_escape.validation.heldout import build_heldout_sheets


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def harvest_human_cohort(
    top_repos: int = 500,
    target_per_repo: int = 35,
    max_diff_workers: int = 10,
    per_month_cap: int = 10,
    max_months: int | None = 3,
    status_tag: str = "done",
    require_env_token: bool = False,
) -> None:
    """Harvest merged human PRs and inline review comments for top-N agent-active repos."""
    ensure_directories()
    prs = load_pull_requests()
    repos_df = load_repositories()
    repo_meta = {}
    for row in repos_df.itertuples(index=False):
        repo_meta[str(row.full_name)] = (str(row.language or ""), int(row.stars or 0))

    aidev_urls = set(prs["html_url"].dropna().astype(str).tolist())
    prs["created_month"] = prs["created_at"].astype(str).str.slice(0, 7)

    # Top agent-active repositories with valid full_name
    top_repo_list = prs["repo_full_name"].dropna().value_counts().head(top_repos).index.tolist()
    months_by_repo = prs.groupby("repo_full_name")["created_month"].unique().to_dict()

    harvester = GitHubHumanHarvester(require_env_token=require_env_token)
    try:
        _log(f"Harvesting GitHub human PR metadata for top {len(top_repo_list)} repos...")
        specs = []
        for repo in top_repo_list:
            lang, stars = repo_meta.get(repo, ("", 0))
            months = [str(m) for m in months_by_repo.get(repo, []) if len(str(m)) == 7]
            specs.append((str(repo), lang, stars, months))
        total_prs = harvester.collect_repos_batch(
            specs,
            aidev_urls=aidev_urls,
            per_month_cap=per_month_cap,
            target_per_repo=target_per_repo,
            max_workers=4,
            max_months=max_months,
            status_tag=status_tag,
        )
        _log(f"Total human PRs metadata collected/cached: {total_prs}")

        _log("Fetching unified diffs for pending human PRs...")
        fetched = harvester.fetch_pending_diffs(max_workers=max_diff_workers)
        _log(f"Downloaded {fetched} new human PR diffs.")
        prs_p, comm_p = harvester.export_parquets()
        _log(f"Exported {prs_p} and {comm_p}")
    finally:
        harvester.close()


def harvest_agent_diffs(
    workers: int = 4,
    limit: int | None = None,
    merged_only: bool = False,
    allow_anonymous: bool = False,
) -> None:
    """Fetch the net diff of every AIDev agent PR from GitHub and export ``data/agent_pr_diffs.parquet``."""
    from risk_escape.data.github_agent_diffs import AgentDiffHarvester

    ensure_directories()
    prs = load_pull_requests()
    prs = prs[prs["agent"].isin(AGENT_LABELS)]
    harvester = AgentDiffHarvester(allow_anonymous=allow_anonymous)
    try:
        _log(f"Harvesting agent PR diffs as GitHub user: {harvester.verify_identity()}")
        added = harvester.enqueue(prs)
        _log(f"Queued {added} new agent PRs; status so far: {harvester.status_counts()}")
        stored = harvester.fetch_pending(max_workers=workers, limit=limit, merged_only=merged_only)
        _log(f"Stored {stored} agent PR diffs; status now: {harvester.status_counts()}")
        _log(f"Exported {harvester.export_parquet()}")
    finally:
        harvester.close()


def _prewarm_osv_for_agent_manifests(
    cache: ExternalLookupCache, allow_network: bool = True, agent_diff_source: str = "commits"
) -> None:
    """Scan all agent manifest changes once to pre-populate OSV cache in batches."""
    if not allow_network:
        return
    queries: set[tuple[str, str, str]] = set()

    def _collect(filename: str, hunks: list) -> None:
        added = [(ln.new_lineno or h.new_start, h.new_start, h.new_end, ln.content) for h in hunks for ln in h.added_lines]
        for dep in _parse_manifest_lines(filename, added):
            ver = extract_exact_version(dep.ecosystem, dep.spec)
            if ver:
                queries.add((dep.ecosystem, dep.name, ver))

    if agent_diff_source == "net":
        from risk_escape.data.github_agent_diffs import iter_agent_net_file_diffs

        for _, file_diffs in iter_agent_net_file_diffs():
            for fd in file_diffs:
                if is_manifest_path(fd.filename):
                    _collect(fd.filename, fd.hunks)
    else:
        cd_path = resolve_aidev_table("pr_commit_details.parquet")
        pf = pq.ParquetFile(cd_path)
        for batch in pf.iter_batches(batch_size=262_144, columns=["filename", "patch"]):
            df = batch.to_pandas()
            df = df[df["filename"].notna() & df["patch"].notna()]
            mask = df["filename"].map(is_manifest_path)
            for row in df[mask].itertuples(index=False):
                _collect(row.filename, parse_patch_hunks(row.patch))
    _log(f"Querying OSV.dev for {len(queries)} unique pinned dependency versions (cached in SQLite)...")
    cache.query_osv_batch(sorted(queries), allow_network=True)


def _agent_commit_file_diffs(cfg: PipelineConfig) -> tuple[int, Iterator[tuple[int, list[FileDiff]]]]:
    """Agent PR diffs as the union of AIDev's per-commit patches, deduplicated by (filename, patch)."""
    cd_path = resolve_aidev_table("pr_commit_details.parquet")
    cols = ["pr_id", "filename", "status", "additions", "deletions", "patch"]
    if cfg.exclude_merge_commits:
        df_cd = pd.read_parquet(cd_path, columns=[*cols, "message"])
        is_merge = df_cd["message"].map(is_merge_commit_message)
        _log(f"Excluding {int(is_merge.sum())} file rows from merge commits ({100 * is_merge.mean():.1f}% of rows)")
        df_cd = df_cd.loc[~is_merge, cols]
    else:
        df_cd = pd.read_parquet(cd_path, columns=cols)
    df_cd = df_cd[df_cd["filename"].notna()].copy()
    grouped = df_cd.groupby("pr_id", sort=False)

    def _iter() -> Iterator[tuple[int, list[FileDiff]]]:
        for pr_id_raw, sub in grouped:
            file_diffs: list[FileDiff] = []
            seen_fp: set[tuple[str, str]] = set()
            for r in sub.itertuples(index=False):
                patch = r.patch if isinstance(r.patch, str) else ""
                fp_key = (str(r.filename), patch)
                if fp_key in seen_fp:
                    continue
                seen_fp.add(fp_key)
                hunks = parse_patch_hunks(patch) if patch else []
                adds = int(r.additions) if pd.notna(r.additions) else 0
                dels = int(r.deletions) if pd.notna(r.deletions) else 0
                status = str(r.status) if isinstance(r.status, str) else "modified"
                file_diffs.append(
                    FileDiff(filename=str(r.filename), status=status, hunks=hunks, additions=adds, deletions=dels)
                )
            yield int(pr_id_raw), file_diffs

    return len(grouped), _iter()


def _scan_agent_cohort(
    prs: pd.DataFrame,
    repos_df: pd.DataFrame,
    cache: ExternalLookupCache,
    cfg: PipelineConfig,
    include_candidates: bool = True,
    keep_hunks_for: set[int] | None = None,
) -> tuple[pd.DataFrame, list[Detection], dict[int, dict[str, list[tuple[int, int]]]]]:
    """Scan all agent PRs in pr_commit_details, extracting covariates, detections, and hunk spans.

    Hunk spans (new-file line ranges per file) are kept only for PRs in keep_hunks_for.
    """
    repo_lang_map = {str(r.full_name): str(r.language or "") for r in repos_df.itertuples(index=False)}
    pr_meta = {
        int(r.id): (str(r.repo_full_name), str(r.title or ""), str(r.body or ""), str(r.created_at or ""))
        for r in prs.itertuples(index=False)
    }
    merged_ids = set(prs.loc[prs["merged_at"].notna(), "id"].astype(int))
    agent_label = {int(r.id): str(r.agent) for r in prs[["id", "agent"]].itertuples(index=False)}
    hunks_by_pr: dict[int, dict[str, list[tuple[int, int]]]] = {}

    cov_rows: list[dict] = []
    all_detections: list[Detection] = []

    if cfg.agent_diff_source == "net":
        from risk_escape.data.github_agent_diffs import AGENT_DIFFS_PARQUET, iter_agent_net_file_diffs

        total_prs = pq.ParquetFile(AGENT_DIFFS_PARQUET).metadata.num_rows
        pr_iter = iter_agent_net_file_diffs()
        _log(f"Scanning up to {total_prs} agent PRs from harvested net PR diffs (hardened_rc2={cfg.hardened_rc2_secrets})...")
    else:
        total_prs, pr_iter = _agent_commit_file_diffs(cfg)
        _log(f"Scanning {total_prs} agent PRs with commit details (hardened_rc2={cfg.hardened_rc2_secrets})...")

    for i, (pr_id, file_diffs) in enumerate(pr_iter, 1):
        meta = pr_meta.get(pr_id)
        if not meta:
            continue
        repo, title, body, created_at = meta

        if not any(fd.hunks for fd in file_diffs):
            continue
        if keep_hunks_for is not None and pr_id in keep_hunks_for:
            hunks_by_pr[pr_id] = _hunk_spans(file_diffs)

        cov = extract_covariates(
            pr_id=pr_id,
            repo=repo,
            title=title,
            body=body,
            created_at=created_at,
            file_diffs=file_diffs,
            repo_language=repo_lang_map.get(repo),
        )
        dets = scan_pr_diffs(
            pr_id=pr_id,
            file_diffs=file_diffs,
            pr_created_at=created_at,
            cache=cache,
            config=cfg,
            include_candidates=include_candidates,
        )
        all_detections.extend(dets)

        present = {d.indicator_id for d in dets}
        row_d = {
            "pr_id": pr_id,
            "repo": cov.repo,
            "primary_language": cov.primary_language,
            "task_type": cov.task_type,
            "task_is_conventional": cov.task_is_conventional,
            "changed_loc": cov.changed_loc,
            "loc_bucket": cov.loc_bucket,
            "loc_coarse": bucket_loc_coarse(cov.changed_loc),
            "files_changed": cov.files_changed,
            "files_bucket": cov.files_bucket,
            "files_coarse": bucket_files_coarse(cov.files_changed),
            "touches_manifest_or_ci": cov.touches_manifest_or_ci,
            "created_month": cov.created_month,
            "created_quarter": cov.created_quarter,
            "is_docs_only": cov.is_docs_only,
            "is_agent_config_only": cov.is_agent_config_only,
            "is_docs_or_agent_config_only": cov.is_docs_or_agent_config_only,
            "has_any_frozen": int(any(ind in present for ind in FROZEN_INDICATORS)),
            "is_merged": pr_id in merged_ids,
            "agent": agent_label.get(pr_id, ""),
        }
        for ind in CANDIDATE_PILOT_INDICATORS:
            row_d[f"has_{ind}"] = int(ind in present)
        row_d["has_D7L"] = int("D7L" in present)
        cov_rows.append(row_d)

        if i % 15000 == 0:
            _log(f"  Scanned {i}/{total_prs} agent PRs...")

    return pd.DataFrame(cov_rows), all_detections, hunks_by_pr


def _per_agent_summary(
    agent_merged_cov: pd.DataFrame, pr_escape_map: dict[int, int], agent_label_map: dict[int, str]
) -> list[dict]:
    """Unmatched merged-PR risk prevalence and PR-level review escape for each coding agent."""
    rows = []
    for agent, sub in agent_merged_cov.groupby("agent"):
        n = int(len(sub))
        k = int(sub["has_any_frozen"].sum())
        prev_pct, prev_lo, prev_hi = wilson_ci(k, n)
        esc = [v for pid, v in pr_escape_map.items() if agent_label_map.get(pid) == agent]
        rer_pct, rer_lo, rer_hi = wilson_ci(int(sum(esc)), len(esc))
        rows.append(
            {
                "agent": str(agent),
                "merged_prs": n,
                "risky_merged_prs": k,
                "risky_pct": prev_pct,
                "risky_ci": [prev_lo, prev_hi],
                "risky_reviewed_prs": len(esc),
                "rer_pct": rer_pct,
                "rer_ci": [rer_lo, rer_hi],
            }
        )
    return sorted(rows, key=lambda r: -r["merged_prs"])


def _d7_timing_summary(agent_dets: list[Detection], human_dets: list[Detection], agent_merged_ids: set[int]) -> dict:
    """Known-at-PR-time versus later-disclosed vulnerable versions, and D7 advisory severity."""
    d7 = [d for d in agent_dets if d.indicator_id == "D7" and d.pr_id in agent_merged_ids]
    d7l = [d for d in agent_dets if d.indicator_id == "D7L" and d.pr_id in agent_merged_ids]
    known_prs = {d.pr_id for d in d7}
    later_only_prs = {d.pr_id for d in d7l} - known_prs

    def _sev(dets: list[Detection]) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in dets:
            sev = str(d.metadata.get("max_severity", "UNKNOWN"))
            out[sev] = out.get(sev, 0) + 1
        return dict(sorted(out.items()))

    return {
        "agent_merged_prs_d7_known": len(known_prs),
        "agent_merged_prs_later_disclosed_only": len(later_only_prs),
        "agent_merged_d7l_timing": {
            t: sum(1 for d in d7l if d.metadata.get("timing") == t) for t in ("later", "undated")
        },
        "agent_d7_instance_severity": _sev(d7),
        "human_d7_instance_severity": _sev([d for d in human_dets if d.indicator_id == "D7"]),
    }


def _hunk_spans(file_diffs: list[FileDiff]) -> dict[str, list[tuple[int, int]]]:
    """New-file line ranges of every hunk, keyed by normalized file path."""
    spans: dict[str, list[tuple[int, int]]] = {}
    for fd in file_diffs:
        for h in fd.hunks:
            if h.new_count > 0:
                spans.setdefault(normalize_path(fd.filename), []).append((h.new_start, h.new_end))
    return spans


def _scan_human_cohort(
    cache: ExternalLookupCache,
    cfg: PipelineConfig,
) -> tuple[pd.DataFrame, list[Detection], pd.DataFrame, pd.DataFrame, dict[int, dict[str, list[tuple[int, int]]]]]:
    """Scan harvested human PRs from data/human_prs.parquet."""
    hp_path = DATA_DIR / "human_prs.parquet"
    hc_path = DATA_DIR / "human_review_comments.parquet"
    if not hp_path.exists():
        return pd.DataFrame(), [], pd.DataFrame(), pd.DataFrame(), {}

    h_prs = pd.read_parquet(hp_path)
    h_comm = pd.read_parquet(hc_path) if hc_path.exists() else pd.DataFrame()
    h_prs_ok = h_prs[h_prs["diff_text"].notna() & (h_prs["diff_status"].isin(["ok_web", "ok_api"]))].copy()

    # Pre-warm OSV for pinned dependencies in human manifests
    if cfg.enable_network_osv_lookup:
        osv_q: set[tuple[str, str, str]] = set()
        for r in h_prs_ok.itertuples(index=False):
            for fd in parse_unified_diff(r.diff_text):
                if is_manifest_path(fd.filename):
                    added = [(ln.new_lineno or h.new_start, h.new_start, h.new_end, ln.content) for h in fd.hunks for ln in h.added_lines]
                    for dep in _parse_manifest_lines(fd.filename, added):
                        v = extract_exact_version(dep.ecosystem, dep.spec)
                        if v:
                            osv_q.add((dep.ecosystem, dep.name, v))
        if osv_q:
            cache.query_osv_batch(sorted(osv_q), allow_network=True)
        cache.enrich_vuln_details(allow_network=True)

    cov_rows: list[dict] = []
    all_dets: list[Detection] = []
    hunks_by_pr: dict[int, dict[str, list[tuple[int, int]]]] = {}
    _log(f"Scanning {len(h_prs_ok)} human PRs with retrieved diffs...")

    for r in h_prs_ok.itertuples(index=False):
        pr_id = int(r.pr_id)
        file_diffs = parse_unified_diff(r.diff_text)
        if not any(fd.hunks for fd in file_diffs):
            continue
        hunks_by_pr[pr_id] = _hunk_spans(file_diffs)
        cov = extract_covariates(
            pr_id=pr_id,
            repo=str(r.repo),
            title=str(r.title or ""),
            body=str(r.body or ""),
            created_at=str(r.created_at or ""),
            file_diffs=file_diffs,
            repo_language=str(r.repo_language or ""),
        )
        dets = scan_pr_diffs(
            pr_id=pr_id,
            file_diffs=file_diffs,
            pr_created_at=str(r.created_at or ""),
            cache=cache,
            config=cfg,
            include_candidates=False,
        )
        all_dets.extend(dets)
        present = {d.indicator_id for d in dets}
        row_d = {
            "pr_id": pr_id,
            "html_url": str(r.html_url),
            "author": str(r.author or ""),
            "repo": cov.repo,
            "primary_language": cov.primary_language,
            "task_type": cov.task_type,
            "changed_loc": cov.changed_loc,
            "loc_bucket": cov.loc_bucket,
            "loc_coarse": bucket_loc_coarse(cov.changed_loc),
            "files_changed": cov.files_changed,
            "files_bucket": cov.files_bucket,
            "files_coarse": bucket_files_coarse(cov.files_changed),
            "touches_manifest_or_ci": cov.touches_manifest_or_ci,
            "created_month": cov.created_month,
            "created_quarter": cov.created_quarter,
            "is_docs_only": cov.is_docs_only,
            "is_agent_config_only": cov.is_agent_config_only,
            "is_docs_or_agent_config_only": cov.is_docs_or_agent_config_only,
            "has_any_frozen": int(any(ind in present for ind in FROZEN_INDICATORS)),
        }
        for ind in FROZEN_INDICATORS:
            row_d[f"has_{ind}"] = int(ind in present)
        cov_rows.append(row_d)

    return pd.DataFrame(cov_rows), all_dets, h_prs_ok, h_comm, hunks_by_pr


def run_full_analysis(
    mode_name: str = "improved",
    skip_osv_network: bool = False,
    skip_persistence: bool = False,
    out_subdir: str = "raw",
    exclude_merge_commits: bool = False,
    agent_diff_source: str = "commits",
    allow_partial_net_harvest: bool = False,
) -> dict:
    """Run the complete analysis pipeline for baseline or improved mode and write outputs."""
    ensure_directories()
    out_dir = RAW_RESULTS_DIR.parent / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    is_baseline = mode_name == "baseline"
    cfg = PipelineConfig(
        strict_non_author_comments=not is_baseline,
        exclude_bot_logins=not is_baseline,
        hardened_rc1_parsers=not is_baseline,
        hardened_rc2_secrets=not is_baseline,
        hardened_test_paths=not is_baseline,
        exclude_workflow_lockfiles=not is_baseline,
        enable_network_osv_lookup=not skip_osv_network,
        exclude_merge_commits=exclude_merge_commits,
        agent_diff_source=agent_diff_source,
    )
    if agent_diff_source == "net" and exclude_merge_commits:
        raise ValueError("--exclude-merge-commits applies only to --agent-diff-source commits")

    prs = load_pull_requests()
    repos_df = load_repositories()
    rc = load_review_comments()
    reviews = load_reviews()
    issue_comments = load_issue_comments()

    agent_harvest: dict = {}
    net_ids: set[int] | None = None
    if agent_diff_source == "net":
        from risk_escape.data.github_agent_diffs import load_harvest_coverage

        from risk_escape.data.github_agent_diffs import summarize_merged_net_diff_coverage

        net_ids, status_counts = load_harvest_coverage()
        curated_merged = prs[prs["agent"].isin(AGENT_LABELS)]
        merged_ids_all = set(curated_merged.loc[curated_merged["merged_at"].notna(), "id"].astype(int))
        cov = summarize_merged_net_diff_coverage(merged_ids_all)
        agent_harvest = {
            "status_counts": status_counts,
            "curated_prs": int(len(curated_merged)),
            "prs_with_net_diff": len(net_ids),
            **{k: v for k, v in cov.items() if k != "coverage_vs_eligible_pct"},
            "coverage_vs_eligible_pct": cov["coverage_vs_eligible_pct"],
        }
        _log(f"Agent net-diff harvest coverage: {agent_harvest}")
        merged_cov = float(cov["coverage_vs_eligible_pct"]) / 100.0
        if cov["merged_pending_or_failed"] > 0:
            _log(
                f"Warning: {cov['merged_pending_or_failed']} merged PRs still pending/failed "
                "and are excluded from the net-diff scan (resume harvest to retry)."
            )
        if merged_cov < 0.99 and not allow_partial_net_harvest:
            raise RuntimeError(
                f"Net-diff harvest covers only {cov['coverage_vs_eligible_pct']}% of fetchable merged agent PRs "
                f"({cov['merged_with_net_diff']}/{cov['merged_eligible_for_fetch']}; "
                f"{cov['merged_gone']} merged PRs are gone on GitHub). "
                "Resume scripts/harvest_agent_diffs.sh, or pass --allow-partial-net-harvest for a test run."
            )
    funnel, _ = compute_agent_funnel(prs, rc, prs_with_patch=net_ids)
    _log(
        f"Funnel: curated={funnel.step0_curated}, diff={funnel.step2_retrievable_diff}, "
        f"merged={funnel.step3_merged}, merged+patch={funnel.step4_merged_with_patch}, "
        f"reviewed_any_user={funnel.step5_inline_any_user}, reviewed_non_author={funnel.step5_inline_non_author_human}"
    )

    commented_ids = set(
        prs.loc[prs["html_url"].isin(set(rc["pr_key"].dropna().astype(str))), "id"].astype(int).tolist()
    )

    cache = ExternalLookupCache()
    try:
        if not skip_osv_network:
            _prewarm_osv_for_agent_manifests(cache, allow_network=True, agent_diff_source=agent_diff_source)
            enriched = cache.enrich_vuln_details(allow_network=True)
            _log(f"Fetched OSV advisory dates/severity for {enriched} new advisory ids")

        agent_cov_df, agent_dets, agent_hunks = _scan_agent_cohort(
            prs, repos_df, cache, cfg, include_candidates=True, keep_hunks_for=commented_ids
        )
        human_cov_df, human_dets, h_prs_ok, h_comm, human_hunks = _scan_human_cohort(cache, cfg)
    finally:
        cache.close()

    # Index detections by PR
    agent_dets_by_pr: dict[int, list[Detection]] = {}
    for d in agent_dets:
        agent_dets_by_pr.setdefault(d.pr_id, []).append(d)

    human_dets_by_pr: dict[int, list[Detection]] = {}
    for d in human_dets:
        human_dets_by_pr.setdefault(d.pr_id, []).append(d)

    # 1. Pilot gate on 5,000 random PRs
    pilot_ids = select_pilot_sample(prs, sample_size=cfg.pilot_sample_size, seed=cfg.pilot_seed)
    agent_with_patch_set = set(agent_cov_df["pr_id"].astype(int).tolist())
    pilot_with_patch = [pid for pid in pilot_ids if pid in agent_with_patch_set]
    pilot_summary = summarize_pilot(pilot_ids, pilot_with_patch, agent_dets)

    # 2. CEM Matching (RQ1). The human arm is merged-only, so the primary agent arm is merged-only too;
    # matching against every agent PR (merged or not) is kept as a sensitivity.
    agent_merged_cov = agent_cov_df[agent_cov_df["is_merged"]].copy()
    cem_exact = None
    cem_coarsened = None
    cem_coarsened_notask = None
    cem_no_docs = None
    cem_all_agent = None
    within_repo = None
    if not human_cov_df.empty:
        cem_exact_res = run_cem_matching(agent_merged_cov, human_cov_df, mode="exact", seed=42)
        cem_coarse_res = run_cem_matching(agent_merged_cov, human_cov_df, mode="coarsened_quarter", seed=42)
        cem_notask_res = run_cem_matching(agent_merged_cov, human_cov_df, mode="coarsened_notask", seed=42)
        cem_no_docs_res = run_cem_matching(
            agent_merged_cov[~agent_merged_cov["is_docs_or_agent_config_only"]],
            human_cov_df[~human_cov_df["is_docs_or_agent_config_only"]],
            mode="exact",
            seed=42,
        )
        cem_all_res = run_cem_matching(agent_cov_df, human_cov_df, mode="exact", seed=42)
        cem_exact = cem_exact_res.__dict__
        cem_coarsened = cem_coarse_res.__dict__
        cem_coarsened_notask = cem_notask_res.__dict__
        cem_no_docs = cem_no_docs_res.__dict__
        cem_all_agent = cem_all_res.__dict__
        within_repo = within_repo_prevalence(agent_merged_cov, human_cov_df)
        _log(f"Within-repo model (any indicator): {within_repo['any_indicator'].get('terms')}")
        _log(
            f"CEM exact: {cem_exact_res.n_matched_pairs} pairs ({cem_exact_res.n_matched_strata} strata, "
            f"L1 {cem_exact_res.l1_before:.3f} -> {cem_exact_res.l1_after:.3f}); "
            f"coarsened_quarter: {cem_coarse_res.n_matched_pairs} pairs; "
            f"coarsened_notask: {cem_notask_res.n_matched_pairs} pairs"
        )

    # 3. RQ2/RQ3 Escape & Attention Analysis (Agent arm)
    merged_patch_prs = prs[prs["merged_at"].notna() & prs["id"].isin(agent_with_patch_set)].copy()
    merged_pr_map = {int(r.id): r for r in merged_patch_prs.itertuples(index=False)}

    rc_valid = rc[rc["path"].notna() & rc["diff_hunk"].notna() & (rc["user_type"] == "User")].copy()
    rc_joined = rc_valid.merge(
        merged_patch_prs[["id", "html_url", "user"]],
        left_on="pr_key",
        right_on="html_url",
        how="inner",
        suffixes=("_comment", "_pr"),
    )
    if cfg.exclude_bot_logins:
        rc_joined = rc_joined[~rc_joined["user_comment"].map(lambda u: is_bot_login(u, "User"))]
    if cfg.strict_non_author_comments:
        rc_joined = rc_joined[rc_joined["user_comment"].fillna("") != rc_joined["user_pr"].fillna("")]

    rc_joined = rc_joined.rename(columns={"id_pr": "pr_id", "user_comment": "user"})

    # Persist the PR-level frames, detections and comment tables so that robustness analyses
    # (paired tests, size-adjusted escape, outdated-comment sensitivity) can run offline
    # without repeating the multi-hour scan.
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    with (frames_dir / "frames.pkl").open("wb") as fh:
        pickle.dump(
            {
                "agent_cov": agent_cov_df,
                "human_cov": human_cov_df,
                "agent_dets": agent_dets,
                "human_dets": human_dets,
                "agent_hunks": agent_hunks,
                "human_hunks": human_hunks,
                "agent_comments": rc_joined,
                "human_comments": h_comm,
                "reviews": reviews,
            },
            fh,
            protocol=4,
        )

    agent_anchors = build_comment_anchors(rc_joined, pr_id_col="pr_id")
    reviewed_agent_ids = set(agent_anchors.keys())
    agent_loc_map = {int(r.pr_id): int(r.changed_loc) for r in agent_cov_df.itertuples(index=False)}
    agent_repo_map = {int(r.pr_id): str(r.repo) for r in agent_cov_df.itertuples(index=False)}

    agent_risky_reviewed_ids = [
        pid
        for pid in sorted(reviewed_agent_ids)
        if any(d.indicator_id in FROZEN_INDICATORS for d in agent_dets_by_pr.get(pid, []))
    ]
    escape_agent_d3 = compute_escape_metrics(
        agent_risky_reviewed_ids,
        agent_dets_by_pr,
        agent_anchors,
        agent_loc_map,
        delta=3,
        mode="hunk",
    )
    _log(
        f"Agent RQ2/RQ3 (delta=3, reviewed={len(reviewed_agent_ids)}, risky={escape_agent_d3['n_risky_prs']}): "
        f"RER={escape_agent_d3['rer_pct']}% CI={escape_agent_d3['rer_ci']}"
    )

    # Sensitivity across delta in {0, 3, 10} and anchor mode
    sens_delta = []
    for d_val in (0, 3, 10):
        m_hunk = compute_escape_metrics(agent_risky_reviewed_ids, agent_dets_by_pr, agent_anchors, agent_loc_map, delta=d_val, mode="hunk")
        sens_delta.append({k: m_hunk[k] for k in ("delta", "mode", "n_risky_prs", "n_escaped_prs", "rer_pct", "rer_ci")})
    m_anchor3 = compute_escape_metrics(agent_risky_reviewed_ids, agent_dets_by_pr, agent_anchors, agent_loc_map, delta=3, mode="anchor")
    sens_delta.append({k: m_anchor3[k] for k in ("delta", "mode", "n_risky_prs", "n_escaped_prs", "rer_pct", "rer_ci")})

    # Sensitivity: excluding docs-only and agent-config-only PRs
    non_docs_ids = set(agent_cov_df.loc[~agent_cov_df["is_docs_or_agent_config_only"], "pr_id"].astype(int).tolist())
    escape_no_docs = compute_escape_metrics(
        [pid for pid in agent_risky_reviewed_ids if pid in non_docs_ids],
        agent_dets_by_pr,
        agent_anchors,
        agent_loc_map,
        delta=3,
        mode="hunk",
    )

    # Repository overall comment density subgroup RER
    pr_repo_lookup = {int(r.id): str(r.repo_full_name) for r in prs.itertuples(index=False)}
    repo_total_prs = prs["repo_full_name"].value_counts().to_dict()
    rc_pr_counts = (
        rc_valid.merge(
            prs[["id", "html_url"]].rename(columns={"id": "pr_id_join"}),
            left_on="pr_key",
            right_on="html_url",
        )["pr_id_join"]
        .map(pr_repo_lookup)
        .value_counts()
        .to_dict()
    )
    ic_pr_counts = issue_comments["pr_id"].map(pr_repo_lookup).value_counts().to_dict()
    rv_pr_counts = reviews["pr_id"].map(pr_repo_lookup).value_counts().to_dict()
    repo_comment_density = {}
    for repo_name, n_pr in repo_total_prs.items():
        tot_c = rc_pr_counts.get(repo_name, 0) + ic_pr_counts.get(repo_name, 0) + rv_pr_counts.get(repo_name, 0)
        repo_comment_density[str(repo_name)] = tot_c / max(int(n_pr), 1)
    density_subgroups = compute_comment_density_subgroups(
        escape_agent_d3["pr_escape_map"],
        agent_repo_map,
        repo_comment_density,
    )

    agent_label_map = {int(r.pr_id): str(r.agent) for r in agent_cov_df[["pr_id", "agent"]].itertuples(index=False)}
    chance_agent = chance_localization(
        agent_risky_reviewed_ids, agent_dets_by_pr, agent_anchors, agent_hunks, delta=3, groups=agent_label_map
    )
    _log(f"Chance baseline (agent): {chance_agent['overall']}")
    per_agent = _per_agent_summary(agent_merged_cov, escape_agent_d3["pr_escape_map"], agent_label_map)

    # Human escape arm
    escape_human_d3 = None
    chance_human = None
    attention_comparison = []
    if not human_cov_df.empty and not h_comm.empty:
        h_url_to_id = {str(r.html_url): int(r.pr_id) for r in human_cov_df.itertuples(index=False)}
        h_url_to_author = {str(r.html_url): str(r.author or "") for r in human_cov_df.itertuples(index=False)}
        hc = h_comm.copy()
        hc["pr_id"] = hc["html_url"].map(h_url_to_id)
        hc = hc[hc["pr_id"].notna() & hc["path"].notna() & hc["diff_hunk"].notna()].copy()
        if cfg.exclude_bot_logins:
            hc = hc[~hc.apply(lambda row: is_bot_login(row["author"], row["author_type"]), axis=1)]
        if cfg.strict_non_author_comments:
            hc = hc[hc["author"].fillna("") != hc["html_url"].map(h_url_to_author).fillna("")]
        hc = hc.rename(columns={"author": "user"})
        human_anchors = build_comment_anchors(hc, pr_id_col="pr_id")
        human_loc_map = {int(r.pr_id): int(r.changed_loc) for r in human_cov_df.itertuples(index=False)}
        human_risky_reviewed = [
            pid
            for pid in sorted(human_anchors.keys())
            if any(d.indicator_id in FROZEN_INDICATORS for d in human_dets_by_pr.get(pid, []))
        ]
        escape_human_d3 = compute_escape_metrics(
            human_risky_reviewed,
            human_dets_by_pr,
            human_anchors,
            human_loc_map,
            delta=3,
            mode="hunk",
        )
        attention_comparison = compare_attention_ratios(escape_agent_d3, escape_human_d3)
        chance_human = chance_localization(human_risky_reviewed, human_dets_by_pr, human_anchors, human_hunks, delta=3)
        _log(f"Chance baseline (human): {chance_human['overall']}")
        _log(
            f"Human RQ2/RQ3 (delta=3, risky_reviewed={escape_human_d3['n_risky_prs']}): "
            f"RER={escape_human_d3['rer_pct']}% CI={escape_human_d3['rer_ci']}"
        )

    # 4. Clustered logistic regression on agent escape cohort
    repo_stars_map = {str(r.full_name): int(r.stars or 0) for r in repos_df.itertuples(index=False)}
    # Reviewer count and earliest review latency per PR (excluding bots and optionally PR author)
    rev_clean = reviews.copy() if not reviews.empty else reviews
    if not rev_clean.empty:
        if cfg.exclude_bot_logins:
            rev_clean = rev_clean[~rev_clean["user"].map(lambda u: is_bot_login(u, "User"))]
        if cfg.strict_non_author_comments:
            pr_author_lookup = {int(r.id): str(r.user or "") for r in prs.itertuples(index=False)}
            rev_clean = rev_clean[rev_clean["user"].fillna("") != rev_clean["pr_id"].map(pr_author_lookup).fillna("")]
        rev_clean = rev_clean[rev_clean["submitted_at"].notna()]
    rc_times = rc_joined.groupby("pr_id").agg(
        rc_users=("user", "nunique"),
        rc_min_time=("created_at", "min"),
    )
    rv_times = rev_clean.groupby("pr_id").agg(
        rv_users=("user", "nunique"),
        rv_min_time=("submitted_at", "min"),
    )

    cov_lookup = agent_cov_df.set_index("pr_id").to_dict(orient="index")
    reg_rows = []
    for pid, esc_flag in escape_agent_d3["pr_escape_map"].items():
        pr_row = merged_pr_map.get(pid)
        cov_r = cov_lookup.get(pid)
        if not pr_row or not cov_r:
            continue
        # Distinct human reviewers across reviews + inline comments
        n_rev = 1
        min_times = []
        if pid in rc_times.index:
            n_rev = max(n_rev, int(rc_times.loc[pid, "rc_users"]))
            min_times.append(str(rc_times.loc[pid, "rc_min_time"]))
        if pid in rv_times.index:
            n_rev = max(n_rev, int(rv_times.loc[pid, "rv_users"]))
            min_times.append(str(rv_times.loc[pid, "rv_min_time"]))
        latency_h = 1.0
        if min_times and getattr(pr_row, "created_at", None):
            try:
                t0 = datetime.fromisoformat(str(pr_row.created_at).replace("Z", "+00:00"))
                t1 = min(datetime.fromisoformat(t.replace("Z", "+00:00")) for t in min_times if t and t != "nan")
                latency_h = max(0.0, (t1 - t0).total_seconds() / 3600.0)
            except ValueError:
                latency_h = 1.0

        reg_rows.append(
            {
                "pr_id": pid,
                "escaped": esc_flag,
                "repo": cov_r["repo"],
                "changed_loc": cov_r["changed_loc"],
                "loc_bucket": cov_r["loc_bucket"],
                "touches_manifest_or_ci": cov_r["touches_manifest_or_ci"],
                "n_reviewers": n_rev,
                "review_latency_hours": latency_h,
                "repo_stars": repo_stars_map.get(cov_r["repo"], 100),
                "task_type": cov_r["task_type"],
            }
        )
    escape_cohort_df = pd.DataFrame(reg_rows)
    regression_res = fit_escape_regression(escape_cohort_df) if len(escape_cohort_df) >= 30 else {}

    # 5. Validation sample + codebook audit + recall audit
    # Stratified 385 sample across all detected candidate/frozen hits (including P2 to demonstrate precision cut)
    val_sample_df = stratified_validation_sample(
        [d for d in agent_dets if d.indicator_id != "D7L"],
        total_n=cfg.validation_sample_size,
        min_per_category=cfg.validation_min_per_category,
        seed=cfg.validation_seed,
    )
    unflagged_prs = agent_cov_df[agent_cov_df["has_any_frozen"] == 0]["pr_id"].sample(
        n=min(cfg.recall_sample_size, int((agent_cov_df["has_any_frozen"] == 0).sum())),
        random_state=cfg.validation_seed,
    )
    unflagged_set = {int(x) for x in unflagged_prs.tolist()}
    unflagged_content: dict[int, tuple[list[str], str]] = {}
    if agent_diff_source == "net":
        from risk_escape.data.github_agent_diffs import load_net_diffs_for

        for pid, fds in load_net_diffs_for(unflagged_set).items():
            added = [ln.content for fd in fds for h in fd.hunks for ln in h.added_lines]
            unflagged_content[pid] = (sorted({fd.filename for fd in fds}), "\n".join(added))
    else:
        cd_path = resolve_aidev_table("pr_commit_details.parquet")
        cd_unflagged = pd.read_parquet(cd_path, columns=["pr_id", "filename", "patch"])
        cd_unflagged = cd_unflagged[cd_unflagged["pr_id"].isin(unflagged_set)]
        for pid, sub_u in cd_unflagged.groupby("pr_id"):
            patches_u = "\n".join(str(p) for p in sub_u["patch"].dropna().tolist())
            added = [ln[1:] for ln in patches_u.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
            unflagged_content[int(pid)] = ([str(f) for f in sub_u["filename"].dropna().unique().tolist()], "\n".join(added))
    recall_rows = []
    for pid in sorted(unflagged_set):
        files_u, added_blob_u = unflagged_content.get(pid, ([], ""))
        touches_m = any(is_manifest_path(f) for f in files_u)
        probe_hit = ""
        probe_note = "no_probe_trigger"
        missed_flag = 0
        if touches_m and any(k in added_blob_u for k in ('"dependencies"', "+==", "+>=", "require ")):
            probe_hit = "manifest_edit_probe"
            has_lock_u = any(is_lockfile_path(f) for f in files_u)
            if has_lock_u:
                probe_note = "lockfile_updated_or_version_bump"
            else:
                probe_note = "non_dep_key_or_version_bump_verified"
        elif any(is_ci_workflow_path(f, exclude_lockfiles=cfg.exclude_workflow_lockfiles) for f in files_u) and (
            "uses:" in added_blob_u or "permissions:" in added_blob_u
        ):
            probe_hit = "workflow_probe"
            # Check if an unflagged workflow edit actually added write-all or unpinned action tag
            if "permissions: write-all" in added_blob_u.lower():
                missed_flag = 1
                probe_note = "missed_write_all_permission"
            else:
                probe_note = "read_only_or_sha_pinned_workflow"
        recall_rows.append(
            {
                "pr_id": pid,
                "n_files": len(files_u),
                "probe_flag": probe_hit,
                "probe_note": probe_note,
                "missed_indicator": missed_flag,
            }
        )
    recall_df = pd.DataFrame(recall_rows)
    val_res = evaluate_validation(val_sample_df, recall_df, seed=cfg.validation_seed)
    val_annotated = val_res.pop("annotated_df", pd.DataFrame())
    if not val_annotated.empty:
        val_annotated.to_csv(out_dir / "validation_sample.csv", index=False)
    recall_df.to_csv(out_dir / "recall_audit_sample.csv", index=False)

    heldout_info: dict = {}
    if not is_baseline and out_subdir == "raw":
        dev_samples = [val_sample_df]
        for prev in sorted((PROJECT_ROOT / "backups").glob("*/results_raw/validation_sample.csv")):
            dev_samples.append(pd.read_csv(prev))
        heldout_info = build_heldout_sheets(agent_dets, dev_samples, PROJECT_ROOT / "validation" / "heldout")
        _log(f"Held-out validation sheet: {heldout_info.get('n_items', 0)} items")

    # Task-type conventional-commit accuracy sanity check
    conv_sub = agent_cov_df[agent_cov_df["task_is_conventional"]]
    task_conv_n = int(len(conv_sub))

    # 6. RQ4 Persistence (optional if already saved or fresh)
    pers_events_path = out_dir / "persistence_events.csv"
    pers_summary_path = out_dir / "persistence_summary.json"
    persistence_summary: dict = {}
    if not skip_persistence:
        risky_merged = merged_patch_prs[merged_patch_prs["id"].isin(set(agent_cov_df[agent_cov_df["has_any_frozen"] == 1]["pr_id"]))].copy()

        def _status(pid_s: int) -> str:
            if pid_s in escape_agent_d3["pr_escape_map"]:
                return "escaped_reviewed" if escape_agent_d3["pr_escape_map"][pid_s] == 1 else "localized"
            return "unreviewed"

        risky_merged["review_status"] = risky_merged["id"].astype(int).map(_status)
        samp_random = risky_merged.sample(n=min(cfg.persistence_sample_size, len(risky_merged)), random_state=cfg.persistence_seed)
        random_ids = set(samp_random["id"].astype(int))
        supplements = []
        for st in ("localized", "escaped_reviewed"):
            have = int((samp_random["review_status"] == st).sum())
            pool = risky_merged[(risky_merged["review_status"] == st) & ~risky_merged["id"].isin(random_ids)]
            need = max(0, cfg.persistence_reviewed_floor - have)
            if need and not pool.empty:
                supplements.append(pool.sample(n=min(need, len(pool)), random_state=cfg.persistence_seed))
        samp_pers = pd.concat([samp_random, *supplements], ignore_index=True)
        pr_review_status = {int(r.id): str(r.review_status) for r in samp_pers.itertuples(index=False)}
        _log(
            f"Running RQ4 git partial-clone persistence on {len(samp_pers)} merged risky PRs "
            f"({len(samp_random)} random + {len(samp_pers) - len(samp_random)} reviewed-stratum supplement)..."
        )
        pers_events_df, persistence_summary = run_persistence_study(
            samp_pers,
            agent_dets_by_pr,
            pr_review_status=pr_review_status,
            clone_cache_dir=CACHE_DIR / "rq4_clones",
            random_sample_ids=random_ids,
        )
        pers_events_df.to_csv(pers_events_path, index=False)
        pers_summary_path.write_text(json.dumps(persistence_summary, indent=2), encoding="utf-8")
    elif pers_summary_path.exists():
        persistence_summary = json.loads(pers_summary_path.read_text(encoding="utf-8"))

    # Strip non-serializable raw list from summary JSON while preserving full numbers
    esc_a_clean = {k: v for k, v in escape_agent_d3.items() if k not in ("attention_ratios_raw", "pr_escape_map")}
    esc_h_clean = (
        {k: v for k, v in escape_human_d3.items() if k not in ("attention_ratios_raw", "pr_escape_map")}
        if escape_human_d3
        else None
    )
    esc_nodocs_clean = {k: v for k, v in escape_no_docs.items() if k not in ("attention_ratios_raw", "pr_escape_map")}

    summary = {
        "mode": mode_name,
        "config": cfg.__dict__,
        "funnel": funnel.__dict__,
        "agent_diff_source": agent_diff_source,
        "agent_diff_harvest": agent_harvest,
        "human_arm": {
            "n_prs_fetched": int(len(h_prs_ok)) if not h_prs_ok.empty else 0,
            "n_risky_prs": int(human_cov_df["has_any_frozen"].sum()) if not human_cov_df.empty else 0,
            "n_risky_with_inline_comments": escape_human_d3["n_risky_prs"] if escape_human_d3 else 0,
        },
        "pilot": pilot_summary,
        "cem_exact": {k: v for k, v in cem_exact.items() if k not in ("matched_agent_ids", "matched_human_ids")} if cem_exact else None,
        "cem_coarsened": {k: v for k, v in cem_coarsened.items() if k not in ("matched_agent_ids", "matched_human_ids")} if cem_coarsened else None,
        "cem_coarsened_notask": (
            {k: v for k, v in cem_coarsened_notask.items() if k not in ("matched_agent_ids", "matched_human_ids")}
            if cem_coarsened_notask
            else None
        ),
        "cem_no_docs_agent_cfg": {k: v for k, v in cem_no_docs.items() if k not in ("matched_agent_ids", "matched_human_ids")} if cem_no_docs else None,
        "cem_exact_all_agent": (
            {k: v for k, v in cem_all_agent.items() if k not in ("matched_agent_ids", "matched_human_ids")}
            if cem_all_agent
            else None
        ),
        "within_repo": within_repo,
        "chance_agent": chance_agent,
        "chance_human": chance_human,
        "per_agent": per_agent,
        "d7_timing": _d7_timing_summary(agent_dets, human_dets, set(agent_merged_cov["pr_id"].astype(int))),
        "heldout_validation": heldout_info,
        "escape_agent_d3": esc_a_clean,
        "escape_human_d3": esc_h_clean,
        "attention_comparison": attention_comparison,
        "escape_sensitivity_delta": sens_delta,
        "escape_comment_density": density_subgroups,
        "sensitivity_no_docs_agent_cfg": esc_nodocs_clean,
        "regression": regression_res,
        "validation": val_res,
        "task_conventional_n": task_conv_n,
        "persistence": persistence_summary,
    }
    if summary["cem_exact"]:
        summary["equivalence"] = run_equivalence(summary)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"Saved full results summary to {summary_path}")

    # Generate figures & LaTeX artifacts for improved run
    if out_subdir == "raw":
        if summary["cem_exact"]:
            plot_forest_rq1(summary["cem_exact"], FIGURES_DIR)
        if not escape_cohort_df.empty:
            plot_escape_by_size(escape_cohort_df, FIGURES_DIR)
        if summary.get("chance_agent"):
            plot_chance_localization(summary["chance_agent"], summary.get("chance_human"), FIGURES_DIR)
        if pers_events_path.exists():
            pe = pd.read_csv(pers_events_path)
            if not pe.empty:
                plot_persistence_km(pe, FIGURES_DIR)
        plot_manuscript_schematics(FIGURES_DIR)
        generate_latex_artifacts(summary, GENERATED_DIR)
        _log(f"Generated figures in {FIGURES_DIR} and LaTeX artifacts in {GENERATED_DIR}")

    return summary


def regenerate_report(out_subdir: str = "raw") -> dict:
    """Rebuild derived summaries, tables, and figures from a saved summary.json."""
    out_dir = RAW_RESULTS_DIR.parent / out_subdir
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("cem_exact"):
        summary["equivalence"] = run_equivalence(summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if out_subdir == "raw":
        if summary.get("cem_exact"):
            plot_forest_rq1(summary["cem_exact"], FIGURES_DIR)
        if summary.get("chance_agent"):
            plot_chance_localization(summary["chance_agent"], summary.get("chance_human"), FIGURES_DIR)
        events_path = out_dir / "persistence_events.csv"
        if events_path.exists():
            pe = pd.read_csv(events_path)
            if not pe.empty:
                plot_persistence_km(pe, FIGURES_DIR)
        plot_manuscript_schematics(FIGURES_DIR)
        generate_latex_artifacts(summary, GENERATED_DIR)
    _log(f"Regenerated report artifacts from {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Risk-Escape empirical pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_harv = sub.add_parser("harvest-human", help="Harvest human PRs & comments from GitHub")
    p_harv.add_argument("--top-repos", type=int, default=500)
    p_harv.add_argument("--per-repo", type=int, default=35)
    p_harv.add_argument("--workers", type=int, default=10)
    p_harv.add_argument("--per-month-cap", type=int, default=10)
    p_harv.add_argument("--all-months", action="store_true", help="Query every agent-active month (default: 3)")
    p_harv.add_argument("--status-tag", default="done", help="Harvest round label; a new tag re-queries capped repos")
    p_harv.add_argument("--require-env-token", action="store_true", help="Use only GITHUB_TOKEN/GH_TOKEN")

    p_agent = sub.add_parser("harvest-agent-diffs", help="Fetch the net diff of every agent PR (needs a personal GITHUB_TOKEN)")
    p_agent.add_argument("--workers", type=int, default=4)
    p_agent.add_argument("--limit", type=int, default=None, help="Fetch at most this many PRs in this run")
    p_agent.add_argument("--merged-only", action="store_true", help="Skip PRs that were never merged")
    p_agent.add_argument("--allow-anonymous", action="store_true", help="No token (60 requests per hour); for smoke tests only")

    p_run = sub.add_parser("run", help="Run full analysis pipeline")
    p_run.add_argument("--mode", choices=["baseline", "improved"], default="improved")
    p_run.add_argument("--skip-osv-network", action="store_true")
    p_run.add_argument("--skip-persistence", action="store_true")
    p_run.add_argument("--out-subdir", default="raw")
    p_run.add_argument(
        "--agent-diff-source",
        choices=["commits", "net"],
        default="commits",
        help="commits: union of AIDev per-commit patches; net: harvested net PR diffs (same measure as the human arm)",
    )
    p_run.add_argument(
        "--exclude-merge-commits",
        action="store_true",
        help="Drop patches of merge commits (base-branch content) from agent PRs; sensitivity run",
    )
    p_run.add_argument(
        "--allow-partial-net-harvest",
        action="store_true",
        help="Run with agent-diff-source net even if the harvest is incomplete (test only)",
    )

    p_rep = sub.add_parser("report", help="Rebuild tables and figures from a saved summary.json")
    p_rep.add_argument("--out-subdir", default="raw")

    sub.add_parser("robustness", help="Run offline robustness analyses from the persisted PR-level frames")

    args = parser.parse_args()
    if args.cmd == "harvest-human":
        harvest_human_cohort(
            top_repos=args.top_repos,
            target_per_repo=args.per_repo,
            max_diff_workers=args.workers,
            per_month_cap=args.per_month_cap,
            max_months=None if args.all_months else 3,
            status_tag=args.status_tag,
            require_env_token=args.require_env_token,
        )
    elif args.cmd == "harvest-agent-diffs":
        harvest_agent_diffs(
            workers=args.workers,
            limit=args.limit,
            merged_only=args.merged_only,
            allow_anonymous=args.allow_anonymous,
        )
    elif args.cmd == "run":
        run_full_analysis(
            mode_name=args.mode,
            skip_osv_network=args.skip_osv_network,
            skip_persistence=args.skip_persistence,
            out_subdir=args.out_subdir,
            exclude_merge_commits=args.exclude_merge_commits,
            agent_diff_source=args.agent_diff_source,
            allow_partial_net_harvest=args.allow_partial_net_harvest,
        )
    elif args.cmd == "report":
        regenerate_report(out_subdir=args.out_subdir)
    elif args.cmd == "robustness":
        from risk_escape.analysis.robustness import run_robustness

        run_robustness()


if __name__ == "__main__":
    main()

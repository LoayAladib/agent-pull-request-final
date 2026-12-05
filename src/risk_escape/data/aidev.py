"""AIDev dataset loader, cache resolver, and subject-selection funnel builder."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from risk_escape.config import AGENT_LABELS, AIDEV_REPO_ID, AIDEV_REVISION, KNOWN_REVIEW_BOT_LOGINS
from risk_escape.data.diff_parser import FileDiff, parse_patch_hunks


@dataclass
class FunnelReport:
    """Exact PR counts across subject-selection steps."""

    step0_curated: int
    step1_agent_labels: int
    step2_retrievable_diff: int
    step3_merged: int
    step4_merged_with_patch: int
    step5_inline_any_user: int
    step5_inline_non_author_human: int
    agent_breakdown: dict[str, int]


def resolve_aidev_table(filename: str) -> Path:
    """
    Locate an AIDev v4 parquet table from local HuggingFace cache or download it.

    Checks local snapshots first to avoid unnecessary network calls when cached.
    """
    # 1. Try revision v4 strictly offline first
    try:
        local = hf_hub_download(
            AIDEV_REPO_ID,
            filename,
            repo_type="dataset",
            revision=AIDEV_REVISION,
            local_files_only=True,
        )
        return Path(local)
    except Exception:
        pass

    # 2. Fall back to any cached snapshot containing the file (matching v4 cache)
    hub_dir = Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--hao-li--AIDev/snapshots"))
    if hub_dir.exists():
        for snap in sorted(hub_dir.iterdir()):
            candidate = snap / filename
            if candidate.exists():
                return candidate

    # 3. Download from HuggingFace Hub
    downloaded = hf_hub_download(
        AIDEV_REPO_ID,
        filename,
        repo_type="dataset",
        revision=AIDEV_REVISION,
    )
    return Path(downloaded)


def is_bot_login(login: str | None, user_type: str | None = None) -> bool:
    """Identify bot / agent accounts from GitHub user_type or account login."""
    if user_type and str(user_type).lower() == "bot":
        return True
    if not login:
        return True
    low = str(login).strip().lower()
    if low.endswith("[bot]") or low.endswith("-bot"):
        return True
    return low in KNOWN_REVIEW_BOT_LOGINS


def extract_pr_key_from_api_url(pull_request_url: str | None) -> str | None:
    """Convert GitHub API pull_request_url to html_url key (owner/repo/pull/n)."""
    if not pull_request_url:
        return None
    s = str(pull_request_url)
    s = s.replace("https://api.github.com/repos/", "https://github.com/")
    s = s.replace("/pulls/", "/pull/")
    return s


def extract_repo_full_name(repo_url: str | None) -> str | None:
    """Convert repo_url (api or html) to owner/name."""
    if not repo_url:
        return None
    s = str(repo_url).rstrip("/")
    s = s.replace("https://api.github.com/repos/", "")
    s = s.replace("https://github.com/", "")
    return s


_GIT_MERGE_RE = re.compile(r"^\s*Merge (?:branch|remote-tracking branch|pull request|tag|commit) ", re.IGNORECASE)
_BASE_MERGE_RE = re.compile(
    r"^\s*merge\b.*\b(?:main|master|dev|develop|development|next|trunk|staging|upstream|origin)\b", re.IGNORECASE
)


def is_merge_commit_message(message: object) -> bool:
    """Whether a commit message looks like a merge of another branch into the PR branch.

    AIDev stores no parent hashes, so merge commits are recognised by their first line: the messages
    git and GitHub generate, and hand-written merges that name a base branch. The patch of such a
    commit is the diff against its first parent and carries every change made on the merged branch,
    which is not the PR's own work.
    """
    if not isinstance(message, str):
        return False
    first = message.split("\n", 1)[0]
    return bool(_GIT_MERGE_RE.match(first) or _BASE_MERGE_RE.match(first))


def load_pull_requests() -> pd.DataFrame:
    """Load AIDev v4 curated pull_request table."""
    df = pd.read_parquet(resolve_aidev_table("pull_request.parquet"))
    df["repo_full_name"] = df["repo_url"].map(extract_repo_full_name)
    return df


def load_repositories() -> pd.DataFrame:
    """Load AIDev v4 curated repository table."""
    return pd.read_parquet(resolve_aidev_table("repository.parquet"))


def load_review_comments() -> pd.DataFrame:
    """Load AIDev v4 pr_review_comments table with normalized pr_key."""
    rc = pd.read_parquet(resolve_aidev_table("pr_review_comments.parquet"))
    rc["pr_key"] = rc["pull_request_url"].map(extract_pr_key_from_api_url)
    return rc


def load_reviews() -> pd.DataFrame:
    """Load AIDev v4 pr_reviews table."""
    return pd.read_parquet(resolve_aidev_table("pr_reviews.parquet"))


def load_issue_comments() -> pd.DataFrame:
    """Load AIDev v4 pr_comments table."""
    return pd.read_parquet(resolve_aidev_table("pr_comments.parquet"))


def compute_agent_funnel(
    prs: pd.DataFrame | None = None,
    rc: pd.DataFrame | None = None,
    prs_with_patch: set[int] | None = None,
) -> tuple[FunnelReport, set[int]]:
    """Compute exact subject selection funnel steps 0-5 and PR IDs with patches.

    ``prs_with_patch`` overrides the set of PRs with a retrievable diff (used when the agent arm is
    read from harvested net PR diffs instead of AIDev's per-commit patches).
    """
    if prs is None:
        prs = load_pull_requests()
    if rc is None:
        rc = load_review_comments()

    if prs_with_patch is None:
        cd_path = resolve_aidev_table("pr_commit_details.parquet")
        pf = pq.ParquetFile(cd_path)
        prs_with_patch = set()
        for batch in pf.iter_batches(batch_size=262_144, columns=["pr_id", "patch"]):
            b_df = batch.to_pandas()
            valid_ids = b_df.loc[b_df["patch"].notna(), "pr_id"].unique()
            prs_with_patch.update(int(x) for x in valid_ids)

    step0 = len(prs)
    step1_df = prs[prs["agent"].isin(AGENT_LABELS)]
    step1 = len(step1_df)
    step2_df = step1_df[step1_df["id"].isin(prs_with_patch)]
    step2 = len(step2_df)
    step3_df = step1_df[step1_df["merged_at"].notna()]
    step3 = len(step3_df)
    step4_df = step3_df[step3_df["id"].isin(prs_with_patch)]
    step4 = len(step4_df)

    valid_rc = rc[rc["path"].notna() & rc["diff_hunk"].notna()].copy()
    valid_rc_user = valid_rc[valid_rc["user_type"] == "User"]
    joined = valid_rc_user.merge(
        step4_df[["id", "html_url", "user"]],
        left_on="pr_key",
        right_on="html_url",
        how="inner",
        suffixes=("_comment", "_pr"),
    )
    step5_any = int(joined["id_pr"].nunique())

    non_bot_mask = ~joined["user_comment"].map(lambda u: is_bot_login(u, "User")).astype(bool)
    non_author_mask = (joined["user_comment"].fillna("") != joined["user_pr"].fillna("")).astype(bool)
    step5_non_author = int(joined.loc[non_bot_mask & non_author_mask, "id_pr"].nunique())

    report = FunnelReport(
        step0_curated=step0,
        step1_agent_labels=step1,
        step2_retrievable_diff=step2,
        step3_merged=step3,
        step4_merged_with_patch=step4,
        step5_inline_any_user=step5_any,
        step5_inline_non_author_human=step5_non_author,
        agent_breakdown={str(k): int(v) for k, v in step1_df["agent"].value_counts().items()},
    )
    return report, prs_with_patch


def iter_pr_file_diffs(
    target_pr_ids: set[int] | None = None,
    batch_size: int = 100_000,
) -> Iterator[tuple[int, list[FileDiff]]]:
    """
    Stream pr_commit_details.parquet grouped by PR into parsed FileDiff lists.

    Note: Because pr_commit_details contains one row per (commit sha, filename),
    to avoid splitting a single PR across batches we first collect row indices or
    read compactly by PR ID partition when target_pr_ids is provided.
    """
    cd_path = resolve_aidev_table("pr_commit_details.parquet")
    cols = ["pr_id", "sha", "filename", "status", "additions", "deletions", "patch"]
    pf = pq.ParquetFile(cd_path)

    # Accumulate rows per PR across batches; PR rows are generally contiguous in parquet,
    # and for filtered subsets (< 100k PRs) holding filtered patches in memory is compact.
    # For full 71k PR streaming with bounded RAM, flush PRs as we go when target_pr_ids
    # or stream chunks grouped by pr_id.
    grouped: dict[int, list[tuple[str, str, str, int, int, str]]] = {}
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        df = batch.to_pandas()
        if target_pr_ids is not None:
            df = df[df["pr_id"].isin(target_pr_ids)]
        if df.empty:
            continue
        for row in df.itertuples(index=False):
            pr_id = int(row.pr_id)
            patch = row.patch if isinstance(row.patch, str) else ""
            fname = row.filename if isinstance(row.filename, str) else ""
            status = row.status if isinstance(row.status, str) else "modified"
            adds = int(row.additions) if pd.notna(row.additions) else 0
            dels = int(row.deletions) if pd.notna(row.deletions) else 0
            sha = row.sha if isinstance(row.sha, str) else ""
            if not fname:
                continue
            grouped.setdefault(pr_id, []).append((sha, fname, status, adds, dels, patch))

    for pr_id, rows in grouped.items():
        file_diffs: list[FileDiff] = []
        # Deduplicate exact identical (filename, patch) across commits in the same PR
        seen_fp: set[tuple[str, str]] = set()
        for _sha, fname, status, adds, dels, patch in rows:
            fp_key = (fname, patch)
            if fp_key in seen_fp:
                continue
            seen_fp.add(fp_key)
            hunks = parse_patch_hunks(patch) if patch else []
            file_diffs.append(
                FileDiff(
                    filename=fname,
                    status=status,
                    hunks=hunks,
                    additions=adds,
                    deletions=dels,
                )
            )
        yield pr_id, file_diffs

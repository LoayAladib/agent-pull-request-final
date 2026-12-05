"""Resumable harvester for the net diff of every AIDev agent pull request.

AIDev stores one patch per commit. The union of those patches is not the PR's diff: merge commits
carry base-branch changes, and lines added and removed again within the PR are still counted. The
human arm is measured from GitHub's net PR diff, so this module fetches the same thing for agent
PRs (``GET /repos/{repo}/pulls/{number}`` with the diff media type) and caches it in SQLite.

GitHub refuses very large diffs on that endpoint. For those PRs the diff is rebuilt from the
per-file patches of ``GET /repos/{repo}/pulls/{number}/files``.

Statuses: ``pending``, ``ok_api`` (diff endpoint), ``ok_files`` (rebuilt from the files endpoint),
``gone`` (repository or PR no longer accessible), ``too_large`` (neither endpoint returned a diff),
``failed`` (transient error; retried on the next run).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from risk_escape.config import CACHE_DIR, DATA_DIR
from risk_escape.data.diff_parser import FileDiff, parse_unified_diff
from risk_escape.data.github_human import get_github_token

API_ROOT = "https://api.github.com"
DIFF_MEDIA_TYPE = "application/vnd.github.v3.diff"
JSON_MEDIA_TYPE = "application/vnd.github+json"
OK_STATUSES = ("ok_api", "ok_files")
AGENT_DIFFS_PARQUET = DATA_DIR / "agent_pr_diffs.parquet"
DEFAULT_FORBIDDEN_LOGIN = "LoayGyg"
MAX_FILE_PAGES = 30


def unified_diff_from_files(files: list[dict]) -> str:
    """Rebuild a unified diff from the entries of the pull-request files endpoint."""
    parts: list[str] = []
    for f in files:
        name = str(f.get("filename") or "")
        if not name:
            continue
        old = str(f.get("previous_filename") or name)
        status = str(f.get("status") or "modified")
        parts.append(f"diff --git a/{old} b/{name}")
        if status == "added":
            parts.append("new file mode 100644")
        elif status == "removed":
            parts.append("deleted file mode 100644")
        elif status == "renamed":
            parts.append(f"rename from {old}")
            parts.append(f"rename to {name}")
        patch = f.get("patch")
        if isinstance(patch, str) and patch:
            parts.append("--- /dev/null" if status == "added" else f"--- a/{old}")
            parts.append("+++ /dev/null" if status == "removed" else f"+++ b/{name}")
            parts.append(patch)
    return "\n".join(parts) + ("\n" if parts else "")


def iter_agent_net_file_diffs(path: Path | None = None, batch_size: int = 1000) -> Iterator[tuple[int, list[FileDiff]]]:
    """Stream (pr_id, parsed file diffs) for every agent PR with a harvested net diff."""
    source = path or AGENT_DIFFS_PARQUET
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run scripts/harvest_agent_diffs.sh with a personal GITHUB_TOKEN first."
        )
    pf = pq.ParquetFile(source)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["pr_id", "diff_text", "diff_status"]):
        df = batch.to_pandas()
        df = df[df["diff_status"].isin(OK_STATUSES) & df["diff_text"].notna()]
        for r in df.itertuples(index=False):
            yield int(r.pr_id), parse_unified_diff(r.diff_text)


def summarize_merged_net_diff_coverage(
    merged_pr_ids: set[int],
    path: Path | None = None,
) -> dict[str, int | float]:
    """Coverage for merged agent PRs, excluding ``gone`` (unreachable on GitHub) from the denominator."""
    source = path or AGENT_DIFFS_PARQUET
    df = pd.read_parquet(source, columns=["pr_id", "diff_status", "diff_chars"])
    sub = df[df["pr_id"].isin(merged_pr_ids)]
    gone_ids = set(sub.loc[sub["diff_status"] == "gone", "pr_id"].astype(int))
    ok_ids = set(
        sub.loc[
            sub["diff_status"].isin(OK_STATUSES) & (sub["diff_chars"].fillna(0) > 0),
            "pr_id",
        ].astype(int)
    )
    pending_failed = sub[sub["diff_status"].isin(("pending", "failed"))]
    eligible = merged_pr_ids - gone_ids
    n_ok = len(ok_ids & merged_pr_ids)
    n_eligible = len(eligible)
    return {
        "merged_prs": len(merged_pr_ids),
        "merged_gone": len(gone_ids & merged_pr_ids),
        "merged_eligible_for_fetch": n_eligible,
        "merged_with_net_diff": n_ok,
        "merged_pending_or_failed": int(len(pending_failed)),
        "coverage_vs_eligible_pct": round(100.0 * n_ok / n_eligible, 2) if n_eligible else 0.0,
    }


def load_harvest_coverage(path: Path | None = None) -> tuple[set[int], dict[str, int]]:
    """PR ids with a non-empty harvested diff, and the count of PRs per harvest status."""
    source = path or AGENT_DIFFS_PARQUET
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run scripts/harvest_agent_diffs.sh with a personal GITHUB_TOKEN first."
        )
    df = pd.read_parquet(source, columns=["pr_id", "diff_status", "diff_chars"])
    ok = df[df["diff_status"].isin(OK_STATUSES) & (df["diff_chars"].fillna(0) > 0)]
    return {int(x) for x in ok["pr_id"]}, {str(k): int(v) for k, v in df["diff_status"].value_counts().items()}


def load_net_diffs_for(pr_ids: set[int], path: Path | None = None) -> dict[int, list[FileDiff]]:
    """Parsed net diffs for a small set of PRs."""
    table = pq.read_table(
        path or AGENT_DIFFS_PARQUET,
        columns=["pr_id", "diff_text", "diff_status"],
        filters=[("pr_id", "in", sorted(pr_ids))],
    ).to_pandas()
    table = table[table["diff_status"].isin(OK_STATUSES) & table["diff_text"].notna()]
    return {int(r.pr_id): parse_unified_diff(r.diff_text) for r in table.itertuples(index=False)}


class AgentDiffHarvester:
    """SQLite-backed collector for the net diffs of agent PRs."""

    def __init__(
        self,
        db_path: Path | None = None,
        token: str | None = None,
        require_env_token: bool = True,
        allow_anonymous: bool = False,
        forbidden_login: str | None = DEFAULT_FORBIDDEN_LOGIN,
    ) -> None:
        self.db_path = db_path or (CACHE_DIR / "github_agent_diffs.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.token = token if token is not None or allow_anonymous else get_github_token(require_env=require_env_token)
        if not self.token and not allow_anonymous:
            raise RuntimeError("GITHUB_TOKEN (or GH_TOKEN) must be set to a personal token.")
        self.forbidden_login = forbidden_login
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "risk-escape-research/0.1"
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"
        self._resume_at = 0.0
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_diffs (
                pr_id INTEGER PRIMARY KEY,
                html_url TEXT NOT NULL,
                repo TEXT NOT NULL,
                number INTEGER NOT NULL,
                merged INTEGER NOT NULL,
                diff_text TEXT,
                diff_status TEXT NOT NULL DEFAULT 'pending',
                fetched_at TEXT
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.session.close()
        self.conn.close()

    # ------------------------------------------------------------------ identity and queue

    def verify_identity(self) -> str:
        """Return the login behind the token and refuse the forbidden (work) account."""
        if not self.token:
            return "anonymous"
        resp = self.session.get(f"{API_ROOT}/user", headers={"Accept": JSON_MEDIA_TYPE}, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub rejected the token (HTTP {resp.status_code}).")
        login = str(resp.json().get("login") or "")
        if self.forbidden_login and login.lower() == self.forbidden_login.lower():
            raise RuntimeError(f"Token belongs to {login}; use a personal account token instead.")
        return login

    def enqueue(self, prs: pd.DataFrame) -> int:
        """Register AIDev PRs (columns id, html_url, number, repo_full_name, merged_at). Returns new rows."""
        before = self.conn.execute("SELECT COUNT(*) FROM agent_diffs").fetchone()[0]
        rows = [
            (int(r.id), str(r.html_url), str(r.repo_full_name), int(r.number), int(pd.notna(r.merged_at)))
            for r in prs.itertuples(index=False)
            if isinstance(r.html_url, str) and isinstance(r.repo_full_name, str) and pd.notna(r.number)
        ]
        self.conn.executemany(
            "INSERT OR IGNORE INTO agent_diffs (pr_id, html_url, repo, number, merged) VALUES (?, ?, ?, ?, ?)", rows
        )
        self.conn.commit()
        return self.conn.execute("SELECT COUNT(*) FROM agent_diffs").fetchone()[0] - before

    def status_counts(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT diff_status, COUNT(*) FROM agent_diffs GROUP BY diff_status").fetchall())

    # ------------------------------------------------------------------ HTTP with rate-limit handling

    def _pause_until(self, epoch: float) -> None:
        with self._lock:
            if epoch > self._resume_at:
                self._resume_at = epoch
                wait = max(0.0, epoch - time.time())
                print(f"[{time.strftime('%H:%M:%S')}]   Rate limit reached; pausing {wait / 60:.1f} min", flush=True)

    def _get(self, url: str, accept: str) -> requests.Response | None:
        for attempt in range(6):
            wait = self._resume_at - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.session.get(url, headers={"Accept": accept}, timeout=60)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if resp.status_code in (403, 429):
                retry_after = resp.headers.get("Retry-After")
                remaining = resp.headers.get("X-RateLimit-Remaining")
                reset = resp.headers.get("X-RateLimit-Reset")
                if retry_after and retry_after.isdigit():
                    self._pause_until(time.time() + int(retry_after) + 1)
                elif remaining == "0" and reset and reset.isdigit():
                    self._pause_until(int(reset) + 5)
                elif "rate limit" in resp.text.lower() or "abuse" in resp.text.lower():
                    self._pause_until(time.time() + 60 * (attempt + 1))
                else:
                    return resp  # a real permission error, not a rate limit
                continue
            if resp.status_code >= 500:
                time.sleep(2 ** (attempt + 1))
                continue
            return resp
        return None

    def _files_fallback(self, repo: str, number: int) -> str | None:
        files: list[dict] = []
        for page in range(1, MAX_FILE_PAGES + 1):
            resp = self._get(f"{API_ROOT}/repos/{repo}/pulls/{number}/files?per_page=100&page={page}", JSON_MEDIA_TYPE)
            if resp is None or resp.status_code != 200:
                return None
            batch = resp.json()
            if not isinstance(batch, list):
                return None
            files.extend(batch)
            if len(batch) < 100:
                break
        return unified_diff_from_files(files)

    def _download(self, pr_id: int, repo: str, number: int) -> tuple[int, str | None, str]:
        resp = self._get(f"{API_ROOT}/repos/{repo}/pulls/{number}", DIFF_MEDIA_TYPE)
        if resp is None:
            return pr_id, None, "failed"
        if resp.status_code == 200:
            return pr_id, resp.text, "ok_api"
        if resp.status_code in (404, 410, 451):
            return pr_id, None, "gone"
        if resp.status_code in (406, 422):
            diff = self._files_fallback(repo, number)
            return (pr_id, diff, "ok_files") if diff is not None else (pr_id, None, "too_large")
        return pr_id, None, "failed"

    # ------------------------------------------------------------------ fetch and export

    def fetch_pending(self, max_workers: int = 4, limit: int | None = None, merged_only: bool = False) -> int:
        """Fetch diffs for pending and previously failed PRs, merged PRs first. Returns diffs stored."""
        q = "SELECT pr_id, repo, number FROM agent_diffs WHERE diff_status IN ('pending', 'failed')"
        if merged_only:
            q += " AND merged = 1"
        q += " ORDER BY merged DESC, pr_id"
        if limit is not None:
            q += f" LIMIT {int(limit)}"
        rows = self.conn.execute(q).fetchall()
        if not rows:
            return 0
        stored = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(self._download, pr_id, repo, number) for pr_id, repo, number in rows]
            for i, fut in enumerate(as_completed(futs), 1):
                pr_id, diff, status = fut.result()
                self.conn.execute(
                    "UPDATE agent_diffs SET diff_text = ?, diff_status = ?, fetched_at = ? WHERE pr_id = ?",
                    (diff, status, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), pr_id),
                )
                stored += int(diff is not None)
                if i % 100 == 0 or i == len(rows):
                    self.conn.commit()
                if i % 500 == 0 or i == len(rows):
                    print(f"[{time.strftime('%H:%M:%S')}]   Agent diff progress: {i}/{len(rows)} (stored={stored})", flush=True)
        self.conn.commit()
        return stored

    def export_parquet(self, out_path: Path | None = None) -> Path:
        """Write every fetched PR (any status except pending) to ``data/agent_pr_diffs.parquet``."""
        target = out_path or AGENT_DIFFS_PARQUET
        target.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema(
            [
                ("pr_id", pa.int64()),
                ("html_url", pa.string()),
                ("repo", pa.string()),
                ("number", pa.int64()),
                ("merged", pa.int64()),
                ("diff_text", pa.large_string()),
                ("diff_chars", pa.int64()),
                ("diff_status", pa.string()),
                ("fetched_at", pa.string()),
            ]
        )
        chunks = pd.read_sql_query(
            "SELECT pr_id, html_url, repo, number, merged, diff_text, LENGTH(diff_text) AS diff_chars, "
            "diff_status, fetched_at FROM agent_diffs WHERE diff_status != 'pending' ORDER BY pr_id",
            self.conn,
            chunksize=500,
        )
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for chunk in chunks:
                chunk["diff_chars"] = chunk["diff_chars"].fillna(0).astype("int64")
                writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
        return target

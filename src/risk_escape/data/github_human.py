"""Resumable SQLite-cached GitHub GraphQL/REST harvester for the human comparison cohort."""

from __future__ import annotations

import calendar
import json
import os
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from risk_escape.config import CACHE_DIR, DATA_DIR
from risk_escape.data.aidev import is_bot_login

GRAPHQL_ENDPOINT = "https://api.github.com/graphql"

SEARCH_PR_QUERY = """
query($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 30, after: $cursor) {
    issueCount
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        number
        title
        body
        url
        createdAt
        mergedAt
        additions
        deletions
        changedFiles
        headRefName
        author { login __typename }
        reviews(first: 20) {
          nodes { author { login __typename } state submittedAt }
        }
        reviewThreads(first: 30) {
          nodes {
            path
            line
            originalLine
            comments(first: 10) {
              nodes {
                author { login __typename }
                body
                path
                diffHunk
                createdAt
              }
            }
          }
        }
      }
    }
  }
}
"""

AGENT_BRANCH_PREFIXES = ("codex/", "copilot/", "cursor/", "devin/", "claude/", "jules/")


def get_github_token(require_env: bool = False) -> str | None:
    """Resolve GitHub token from environment or, unless require_env, the gh CLI keyring."""
    for env_var in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(env_var):
            return os.environ[env_var].strip()
    if require_env:
        raise RuntimeError("GITHUB_TOKEN (or GH_TOKEN) must be set; refusing to fall back to the gh CLI keyring.")
    try:
        res = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=5, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return None


def looks_like_agent_pr(
    html_url: str,
    author_login: str,
    author_type: str,
    head_ref: str,
    body: str,
    aidev_urls: set[str],
) -> bool:
    """Exclude AIDev overlap and agent/bot-authored PRs per AIDev + Robbes et al. heuristics."""
    if html_url in aidev_urls:
        return True
    if is_bot_login(author_login, author_type):
        return True
    href = (head_ref or "").lower()
    if href.startswith(AGENT_BRANCH_PREFIXES):
        return True
    b = body or ""
    if "Co-Authored-By: Claude" in b or "Generated with Claude Code" in b:
        return True
    return False


class GitHubHumanHarvester:
    """SQLite-backed collector for merged human PRs, diffs, and inline review comments."""

    def __init__(self, db_path: Path | None = None, token: str | None = None, require_env_token: bool = False) -> None:
        self.db_path = db_path or (CACHE_DIR / "github_human.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.token = token or get_github_token(require_env=require_env_token)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS repo_status (
                repo TEXT PRIMARY KEY,
                status TEXT,
                fetched_at TEXT,
                pr_count INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS human_prs (
                pr_id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo TEXT NOT NULL,
                number INTEGER NOT NULL,
                html_url TEXT UNIQUE NOT NULL,
                title TEXT,
                body TEXT,
                author TEXT,
                created_at TEXT,
                merged_at TEXT,
                additions INTEGER,
                deletions INTEGER,
                changed_files INTEGER,
                repo_language TEXT,
                repo_stars INTEGER,
                reviews_json TEXT,
                diff_text TEXT,
                diff_status TEXT DEFAULT 'pending'
            );
            CREATE TABLE IF NOT EXISTS human_comments (
                comment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                html_url TEXT NOT NULL,
                repo TEXT NOT NULL,
                pr_number INTEGER NOT NULL,
                author TEXT,
                author_type TEXT,
                path TEXT,
                diff_hunk TEXT,
                body TEXT,
                created_at TEXT
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _graphql_search(self, query_str: str, cursor: str | None = None) -> dict | None:
        if not self.token:
            raise RuntimeError("No GitHub token found. Authenticate gh CLI or set GITHUB_TOKEN.")
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        payload = {"query": SEARCH_PR_QUERY, "variables": {"q": query_str, "cursor": cursor}}
        for attempt in range(4):
            try:
                resp = requests.post(GRAPHQL_ENDPOINT, headers=headers, json=payload, timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    if "errors" in data and not data.get("data"):
                        msg = str(data["errors"])
                        if "RATE_LIMITED" in msg or "rate limit" in msg.lower():
                            time.sleep(5 * (attempt + 1))
                            continue
                        return None
                    return (data.get("data") or {}).get("search")
                if resp.status_code in (403, 429, 502, 503):
                    time.sleep(2 ** (attempt + 1))
                    continue
                return None
            except requests.RequestException:
                time.sleep(1 + attempt)
        return None

    def _fetch_repo_nodes_remote(
        self,
        repo: str,
        aidev_urls: set[str],
        repo_language: str,
        repo_stars: int,
        target_months: list[str],
        per_month_cap: int = 10,
        target_per_repo: int = 24,
        max_months: int | None = 3,
    ) -> tuple[str, list[tuple], list[tuple]]:
        """Worker-safe remote GraphQL fetch returning (repo, pr_rows, comment_rows).

        max_months=None queries every agent-active month of the repository.
        """
        months = sorted(set(target_months or ["2025-06", "2025-07", "2025-09"]))
        if max_months is not None and len(months) > max_months:
            step = max(1, len(months) // max_months)
            months = months[::step][:max_months]

        pr_rows: list[tuple] = []
        comment_rows: list[tuple] = []
        seen_urls: set[str] = set()

        for month in months:
            if len(pr_rows) >= target_per_repo:
                break
            yr, mo = map(int, month.split("-"))
            last_day = calendar.monthrange(yr, mo)[1]
            q = f"repo:{repo} is:pr is:merged created:{month}-01..{month}-{last_day:02d}"
            search_data = self._graphql_search(q)
            if not search_data:
                continue

            month_kept = 0
            for node in search_data.get("nodes") or []:
                if not node or "number" not in node:
                    continue
                html_url = str(node.get("url") or "")
                if html_url in seen_urls:
                    continue
                author_obj = node.get("author") or {}
                author_login = str(author_obj.get("login") or "")
                author_type = "Bot" if author_obj.get("__typename") == "Bot" else "User"
                head_ref = str(node.get("headRefName") or "")
                body = str(node.get("body") or "")

                if looks_like_agent_pr(html_url, author_login, author_type, head_ref, body, aidev_urls):
                    continue

                seen_urls.add(html_url)
                reviews_nodes = (node.get("reviews") or {}).get("nodes") or []
                threads = (node.get("reviewThreads") or {}).get("nodes") or []

                pr_rows.append(
                    (
                        repo,
                        int(node["number"]),
                        html_url,
                        str(node.get("title") or ""),
                        body,
                        author_login,
                        str(node.get("createdAt") or ""),
                        str(node.get("mergedAt") or ""),
                        int(node.get("additions") or 0),
                        int(node.get("deletions") or 0),
                        int(node.get("changedFiles") or 0),
                        repo_language,
                        int(repo_stars),
                        json.dumps(reviews_nodes),
                    )
                )
                for th in threads:
                    for c in (th.get("comments") or {}).get("nodes") or []:
                        ca = c.get("author") or {}
                        c_login = str(ca.get("login") or "")
                        c_type = "Bot" if ca.get("__typename") == "Bot" else "User"
                        if not c.get("path") or not c.get("diffHunk"):
                            continue
                        comment_rows.append(
                            (
                                html_url,
                                repo,
                                int(node["number"]),
                                c_login,
                                c_type,
                                str(c.get("path") or ""),
                                str(c.get("diffHunk") or ""),
                                str(c.get("body") or ""),
                                str(c.get("createdAt") or ""),
                            )
                        )
                month_kept += 1
                if month_kept >= per_month_cap or len(pr_rows) >= target_per_repo:
                    break

        return repo, pr_rows, comment_rows

    def collect_repos_batch(
        self,
        repo_specs: list[tuple[str, str, int, list[str]]],
        aidev_urls: set[str],
        per_month_cap: int = 10,
        target_per_repo: int = 24,
        max_workers: int = 4,
        max_months: int | None = 3,
        status_tag: str = "done",
    ) -> int:
        """Concurrently fetch GraphQL metadata for repos not yet harvested under status_tag.

        A new status_tag re-queries repos harvested earlier with smaller caps; existing PRs
        are kept (INSERT OR IGNORE) and only newly inserted PRs receive comment rows.
        """
        done_rows = self.conn.execute(
            "SELECT repo, pr_count FROM repo_status WHERE status=?", (status_tag,)
        ).fetchall()
        done_map = {r: int(c) for r, c in done_rows}
        pending = [spec for spec in repo_specs if spec[0] not in done_map]
        total_kept = sum(done_map.get(spec[0], 0) for spec in repo_specs)
        if not pending:
            return total_kept

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    self._fetch_repo_nodes_remote,
                    repo,
                    aidev_urls,
                    lang,
                    stars,
                    months,
                    per_month_cap,
                    target_per_repo,
                    max_months,
                )
                for repo, lang, stars, months in pending
            ]
            for i, fut in enumerate(as_completed(futs), 1):
                repo, pr_rows, comment_rows = fut.result()
                inserted_urls: set[str] = set()
                for pr_t in pr_rows:
                    cur = self.conn.execute(
                        """
                        INSERT OR IGNORE INTO human_prs (
                            repo, number, html_url, title, body, author, created_at, merged_at,
                            additions, deletions, changed_files, repo_language, repo_stars, reviews_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        pr_t,
                    )
                    if cur.rowcount > 0:
                        inserted_urls.add(pr_t[2])
                for c_t in comment_rows:
                    if c_t[0] in inserted_urls:
                        self.conn.execute(
                            """
                            INSERT INTO human_comments (
                                html_url, repo, pr_number, author, author_type, path, diff_hunk, body, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            c_t,
                        )
                self.conn.execute(
                    "INSERT OR REPLACE INTO repo_status VALUES (?, ?, datetime('now'), ?)",
                    (repo, status_tag, len(pr_rows)),
                )
                total_kept += len(pr_rows)
                if i % 15 == 0 or i == len(pending):
                    self.conn.commit()
                    print(f"[{time.strftime('%H:%M:%S')}]   GraphQL repo batch: {i}/{len(pending)} done (cumulative PRs: {total_kept})", flush=True)
        self.conn.commit()
        return total_kept

    def _download_single_diff(self, html_url: str, repo: str, number: int) -> tuple[str, str | None, str]:
        """Download raw .diff via REST API (fastest with token) or github.com fallback."""
        if self.token:
            api_url = f"https://api.github.com/repos/{repo}/pulls/{number}"
            for attempt in range(2):
                try:
                    r2 = requests.get(
                        api_url,
                        timeout=20,
                        headers={
                            "Authorization": f"Bearer {self.token}",
                            "Accept": "application/vnd.github.v3.diff",
                        },
                    )
                    if r2.status_code == 200:
                        return html_url, r2.text, "ok_api"
                    if r2.status_code in (403, 429):
                        time.sleep(2 * (attempt + 1))
                        continue
                    break
                except requests.RequestException:
                    time.sleep(1)

        web_url = f"{html_url}.diff"
        try:
            r = requests.get(web_url, timeout=15, headers={"User-Agent": "risk-escape-research/0.1"})
            if r.status_code == 200 and ("diff --git" in r.text[:4000] or r.text == ""):
                return html_url, r.text, "ok_web"
        except requests.RequestException:
            pass
        return html_url, None, "failed"

    def fetch_pending_diffs(self, max_workers: int = 10, limit: int | None = None) -> int:
        """Fetch raw unified diffs for pending human PRs concurrently and cache in SQLite."""
        q = "SELECT html_url, repo, number FROM human_prs WHERE diff_status='pending'"
        if limit is not None:
            q += f" LIMIT {int(limit)}"
        rows = self.conn.execute(q).fetchall()
        if not rows:
            return 0

        fetched = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(self._download_single_diff, url, repo, num) for url, repo, num in rows]
            for i, fut in enumerate(as_completed(futs), 1):
                url, diff_txt, status = fut.result()
                self.conn.execute(
                    "UPDATE human_prs SET diff_text=?, diff_status=? WHERE html_url=?",
                    (diff_txt, status, url),
                )
                if diff_txt is not None:
                    fetched += 1
                if i % 200 == 0 or i == len(rows):
                    self.conn.commit()
                    print(f"[{time.strftime('%H:%M:%S')}]   Diff download progress: {i}/{len(rows)} (ok={fetched})", flush=True)
        self.conn.commit()
        return fetched

    def export_parquets(self, out_dir: Path | None = None) -> tuple[Path, Path]:
        """Export human_prs and human_review_comments parquet files."""
        target = out_dir or DATA_DIR
        target.mkdir(parents=True, exist_ok=True)
        prs_df = pd.read_sql_query("SELECT * FROM human_prs", self.conn)
        comments_df = pd.read_sql_query("SELECT * FROM human_comments", self.conn)
        prs_path = target / "human_prs.parquet"
        comments_path = target / "human_review_comments.parquet"
        prs_df.to_parquet(prs_path, index=False)
        comments_df.to_parquet(comments_path, index=False)
        return prs_path, comments_path

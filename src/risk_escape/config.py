"""Central configuration, frozen/candidate catalog metadata, and filesystem paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
GENERATED_DIR = RESULTS_DIR / "generated"
FIGURES_DIR = RESULTS_DIR / "figures"
TEX_DIR = PROJECT_ROOT / "tex"

AIDEV_REPO_ID = "hao-li/AIDev"
AIDEV_REVISION = "v4"
OBSERVATION_CUTOFF = "2026-11-30T23:59:59Z"

AGENT_LABELS = (
    "OpenAI_Codex",
    "Copilot",
    "Devin",
    "Cursor",
    "Claude_Code",
    "Google_Jules",
)

FROZEN_INDICATORS = ("D1", "D2", "D3", "D7", "S1", "S3", "W1", "W3", "C1", "C2")
CANDIDATE_PILOT_INDICATORS = (
    "D1",
    "D2",
    "D3",
    "D4",
    "D6",
    "D7",
    "S1",
    "S3",
    "W1",
    "W3",
    "C1",
    "C2",
    "P2",
)

INDICATOR_CATEGORY = {
    "D1": "RC1",
    "D2": "RC1",
    "D3": "RC1",
    "D4": "RC1",
    "D5": "RC1",
    "D6": "RC1",
    "D7": "RC1",
    "D7L": "RC1",
    "S1": "RC2",
    "S2": "RC2",
    "S3": "RC2",
    "S4": "RC2",
    "W1": "RC3",
    "W2": "RC3",
    "W3": "RC3",
    "W4": "RC3",
    "W5": "RC3",
    "C1": "RC4",
    "C2": "RC4",
    "C3": "RC4",
    "C4": "RC4",
    "C5": "RC4",
    "P1": "RC5",
    "P2": "RC5",
    "P3": "RC5",
    "P4": "RC5",
}

INDICATOR_NAMES = {
    "D1": "New dependency",
    "D2": "Unpinned version",
    "D3": "Lockfile mismatch",
    "D4": "Non-resolving package",
    "D6": "Non-default source",
    "D7": "Known-vulnerable version",
    "D7L": "Later-disclosed vulnerable version",
    "S1": "Candidate secret",
    "S3": "Key/.env file added",
    "W1": "Permissions broadened",
    "W3": "Mutable action tag",
    "C1": "Analysis suppression",
    "C2": "Test disabled",
    "P2": "Dangerous sink",
}

CATEGORY_NAMES = {
    "RC1": "Dependency and supply chain",
    "RC2": "Secret exposure",
    "RC3": "CI/CD permissions",
    "RC4": "Weakened controls",
    "RC5": "Insecure code patterns",
}

MANIFEST_FILENAMES = {
    "package.json",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-prod.txt",
    "dev-requirements.txt",
    "pyproject.toml",
    "go.mod",
    "cargo.toml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "gemfile",
    "composer.json",
}

LOCKFILE_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "npm-shrinkwrap.json",
    "bun.lockb",
    "bun.lock",
    "poetry.lock",
    "uv.lock",
    "pipfile.lock",
    "pdm.lock",
    "requirements.lock",
    "go.sum",
    "cargo.lock",
    "gemfile.lock",
    "composer.lock",
    "gradle.lockfile",
    "pom.xml.lock",
}

KNOWN_REVIEW_BOT_LOGINS = frozenset(
    {
        "coderabbitai",
        "copilot-pull-request-reviewer",
        "github-actions",
        "dependabot",
        "renovate",
        "sonarcloud",
        "codecov",
        "codecov-commenter",
        "sourcery-ai",
        "greptile-apps",
        "ellipsis-dev",
        "codeclimate",
        "deepsource-autofix",
        "qodo-merge-pro",
        "codiumai-pr-agent",
        "gemini-code-assist",
        "chatgpt-codex-connector",
        "cursor",
        "devin-ai-integration",
        "google-labs-jules",
        "claude",
        "allcontributors",
        "stale",
        "netlify",
        "vercel",
    }
)


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime knobs for baseline vs improved POC runs."""

    strict_non_author_comments: bool = True
    exclude_bot_logins: bool = True
    hardened_rc1_parsers: bool = True
    hardened_rc2_secrets: bool = True
    hardened_test_paths: bool = True
    exclude_workflow_lockfiles: bool = True
    enable_network_registry_lookup: bool = False
    enable_network_osv_lookup: bool = False
    pilot_sample_size: int = 5000
    pilot_seed: int = 42
    default_delta: int = 3
    sensitivity_deltas: tuple[int, ...] = (0, 3, 10)
    persistence_sample_size: int = 1000
    persistence_reviewed_floor: int = 300
    persistence_seed: int = 42
    validation_sample_size: int = 385
    validation_min_per_category: int = 30
    recall_sample_size: int = 200
    validation_seed: int = 42
    top_human_repos: int = 500
    exclude_merge_commits: bool = False
    agent_diff_source: str = "commits"  # "commits" (AIDev per-commit patches) or "net" (harvested PR diffs)


def ensure_directories() -> None:
    """Create output and cache directories if absent."""
    for d in (
        DATA_DIR,
        CACHE_DIR,
        RESULTS_DIR,
        RAW_RESULTS_DIR,
        GENERATED_DIR,
        FIGURES_DIR,
        TEX_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

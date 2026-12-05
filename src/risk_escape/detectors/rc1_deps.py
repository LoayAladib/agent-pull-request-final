"""RC1: Dependency and supply-chain risk indicators (D1, D2, D3, D4, D6, D7)."""

from __future__ import annotations

import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import requests

from risk_escape.config import CACHE_DIR
from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import (
    Detection,
    is_lockfile_path,
    is_manifest_path,
    is_vendor_or_generated_path,
    normalize_path,
)

# Manifest-specific patterns
PKG_JSON_DEP_LINE_RE = re.compile(r'^\s*"(?P<name>(?:@[a-z0-9_.-]+/)?[a-z0-9_.-]+)"\s*:\s*"(?P<spec>[^"]+)"')
PKG_JSON_NON_DEP_KEYS = frozenset(
    {
        "name",
        "version",
        "description",
        "main",
        "module",
        "types",
        "typings",
        "exports",
        "license",
        "author",
        "homepage",
        "repository",
        "bugs",
        "private",
        "type",
        "packageManager",
        "sideEffects",
        "engines",
        "node",
        "npm",
        "pnpm",
        "yarn",
        "label",
        "url",
        "directory",
        "tag",
        "title",
        "displayName",
        "category",
        "command",
        "when",
    }
)
PYPROJECT_NON_DEP_KEYS = frozenset(
    {
        "python",
        "name",
        "version",
        "description",
        "license",
        "readme",
        "requires-python",
        "build-backend",
        "homepage",
        "repository",
        "documentation",
        "source",
        "tracker",
        "changelog",
        "url",
        "line-ending",
        "quote-style",
        "indent-style",
        "target-version",
        "asyncio_mode",
        "strict_equality",
        "image",
        "Homepage",
        "Repository",
        "Documentation",
    }
)
CARGO_NON_DEP_KEYS = frozenset(
    {
        "name",
        "version",
        "edition",
        "authors",
        "description",
        "license",
        "repository",
        "readme",
        "homepage",
        "documentation",
        "path",
        "proc-macro",
        "harness",
        "resolver",
        "rust-version",
    }
)
CARGO_LINT_VALUES = frozenset({"warn", "allow", "deny", "forbid"})
RUFF_RULE_RE = re.compile(r"^[A-Z]{1,5}\d{2,4}$")
PEP508_OPERATOR_RE = re.compile(r"(?:==|>=|<=|~=|!=|>|<|\^|~|@|;|\[)")
POETRY_VALID_SPEC_RE = re.compile(r"^(?:[\^~><=*\d]|git\+|https?://)", re.IGNORECASE)
CARGO_VALID_SPEC_RE = re.compile(r"^(?:[\^~><=*\d]|workspace\s*=\s*true)", re.IGNORECASE)
PKG_JSON_VALID_SPEC_RE = re.compile(
    r"^(?:[\^~><=*\d]|latest$|next$|workspace:|npm:|git\+|git:|https?://|file:)",
    re.IGNORECASE,
)
REQ_LINE_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]+\])?\s*(?P<spec>(?:==|>=|<=|~=|!=|>|<|===)[^;#\s]+)?(?:\s*;.*)?$"
)
PYPROJECT_DEP_RE = re.compile(
    r'''^\s*["'](?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]+\])?\s*(?P<spec>(?:==|>=|<=|~=|!=|>|<|\^|~)[^"';\s]+)?[^"']*["']'''
)
POETRY_DEP_RE = re.compile(r'^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*=\s*["\'](?P<spec>[^"\']+)["\']')
GOMOD_REQ_RE = re.compile(r"^\s*(?:require\s+)?(?P<name>[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/[^\s]+)\s+(?P<spec>v[^\s]+)")
CARGO_DEP_RE = re.compile(
    r'^\s*(?P<name>[A-Za-z0-9_-]+)\s*=\s*(?:"(?P<spec>[^"]+)"|\{[^}]*version\s*=\s*"(?P<spec2>[^"]+)")'
)
GRADLE_DEP_RE = re.compile(
    r"""(?:implementation|api|compileOnly|runtimeOnly|testImplementation|testRuntimeOnly)\s*\(?\s*["'](?P<name>[^:"']+?:[^:"']+?):(?P<spec>[^"']+)["']"""
)
GEMFILE_DEP_RE = re.compile(r"""^\s*gem\s+["'](?P<name>[^"']+)["'](?:\s*,\s*["'](?P<spec>[^"']+)["'])?""")
POM_ARTIFACT_RE = re.compile(r"<artifactId>([^<]+)</artifactId>")
POM_GROUP_RE = re.compile(r"<groupId>([^<]+)</groupId>")
POM_VERSION_RE = re.compile(r"<version>([^<]+)</version>")

NON_DEFAULT_SOURCE_RE = re.compile(
    r"(?:git\+https?://|git\+ssh://|github:|bitbucket:|https?://[^\s\"']+\.(?:tgz|tar\.gz|whl|zip)|--(?:extra-)?index-url\s+|file:|link:|path\s*=\s*)",
    re.IGNORECASE,
)

EXACT_PIN_RE = re.compile(r"^(?:==\s*|v?)?\d+(?:\.\d+){1,3}(?:[-+._][A-Za-z0-9.-]+)?$")


@dataclass(frozen=True)
class ParsedDependency:
    ecosystem: str
    name: str
    spec: str
    line_no: int
    hunk_start: int
    hunk_end: int
    raw_line: str


def manifest_ecosystem(filename: str) -> str:
    name = PurePosixPath(normalize_path(filename)).name.lower()
    if name == "package.json":
        return "npm"
    if name in {"requirements.txt", "requirements-dev.txt", "requirements-prod.txt", "dev-requirements.txt", "pyproject.toml"}:
        return "PyPI"
    if name == "go.mod":
        return "Go"
    if name == "cargo.toml":
        return "crates.io"
    if name in {"pom.xml", "build.gradle", "build.gradle.kts"}:
        return "Maven"
    if name == "gemfile":
        return "RubyGems"
    if name == "composer.json":
        return "Packagist"
    return "unknown"


def is_unpinned_spec(ecosystem: str, spec: str) -> bool:
    s = spec.strip()
    if not s:
        return ecosystem in {"PyPI", "npm", "RubyGems", "crates.io"}
    low = s.lower()
    if low in {"*", "latest", "next", "canary", "main", "master"}:
        return True
    if "git+" in low or "http://" in low or "https://" in low or low.startswith("file:"):
        return True
    if any(tok in s for tok in ("^", "~", ">=", ">", "<=", "<", "||", " - ", "x", "X", "*")):
        return True
    if ecosystem == "PyPI" and not s.startswith("=="):
        return True
    if ecosystem == "npm" and not EXACT_PIN_RE.match(s):
        return True
    if ecosystem == "crates.io" and not s.startswith("="):
        # Cargo bare "1.2.3" acts like "^1.2.3"
        return True
    return False


def extract_exact_version(ecosystem: str, spec: str) -> str | None:
    s = spec.strip()
    if not s:
        return None
    if s.startswith("=="):
        ver = s[2:].strip().split(",")[0].strip()
        return ver if ver and "*" not in ver else None
    if s.startswith(("^", "~", "=")) and re.match(r"^[\^~=]\d", s):
        ver = s[1:].strip()
        return ver if re.match(r"^\d+(?:\.\d+){1,3}", ver) else None
    if EXACT_PIN_RE.match(s):
        return s
    return None


def _parse_manifest_lines(
    filename: str,
    lines: list[tuple[int, int, int, str]],
    hardened: bool = True,
) -> list[ParsedDependency]:
    """Parse dependency entries from (line_no, hunk_start, hunk_end, text) tuples."""
    eco = manifest_ecosystem(filename)
    base = PurePosixPath(normalize_path(filename)).name.lower()
    deps: list[ParsedDependency] = []

    if base == "package.json":
        # Track rough JSON section context where visible in hunk
        in_non_dep_block = False
        for ln, hs, he, text in lines:
            low = text.lower()
            if any(
                blk in low
                for blk in ('"scripts"', '"engines"', '"exports"', '"repository"', '"keywords"', '"contributes"', '"patcheddependencies"')
            ):
                in_non_dep_block = True
            elif any(k in low for k in ('"dependencies"', '"devdependencies"', '"peerdependencies"', '"optionaldependencies"')):
                in_non_dep_block = False
            elif "}" in low and ":" not in low:
                in_non_dep_block = False
            if in_non_dep_block:
                continue
            m = PKG_JSON_DEP_LINE_RE.match(text)
            if not m:
                continue
            name, spec = m.group("name"), m.group("spec")
            if name in PKG_JSON_NON_DEP_KEYS:
                continue
            if hardened:
                if not PKG_JSON_VALID_SPEC_RE.match(spec.strip()):
                    continue
            else:
                if not re.match(r"^(?:[\^~><=*\d]|latest|next|workspace:|npm:|git|http|file:)", spec, re.I):
                    continue
            deps.append(ParsedDependency(eco, name, spec, ln, hs, he, text))
        return deps

    if base == "composer.json":
        for ln, hs, he, text in lines:
            m = PKG_JSON_DEP_LINE_RE.match(text)
            if m and "/" in m.group("name"):
                deps.append(ParsedDependency(eco, m.group("name"), m.group("spec"), ln, hs, he, text))
        return deps

    if base.endswith(".txt"):
        for ln, hs, he, text in lines:
            s = text.strip()
            if not s or s.startswith(("#", "-r ", "--requirement", "-c ", "--constraint", "-e ", "-f ", "--find-links", "--index-url", "--extra-index-url")):
                continue
            s_clean = s.split("#", 1)[0].strip()
            m = REQ_LINE_RE.match(s_clean)
            if m:
                deps.append(ParsedDependency(eco, m.group("name").lower(), m.group("spec") or "", ln, hs, he, text))
        return deps

    if base == "pyproject.toml":
        in_non_dep_toml_sec = False
        in_dep_toml_sec = False
        for ln, hs, he, text in lines:
            s = text.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("["):
                sec = s.lower()
                if any(tok in sec for tok in ("dependencies", "poetry.group")) and "urls" not in sec:
                    in_dep_toml_sec = True
                    in_non_dep_toml_sec = False
                elif any(
                    tok in sec
                    for tok in (
                        "[project.urls",
                        "[project.scripts",
                        "[project.gui-scripts",
                        "[project.entry-points",
                        "[build-system",
                        "[tool.ruff",
                        "[tool.black",
                        "[tool.mypy",
                        "[tool.pytest",
                        "[tool.coverage",
                        "[tool.isort",
                        "[tool.hatch",
                        "[tool.setuptools",
                    )
                ):
                    in_non_dep_toml_sec = True
                    in_dep_toml_sec = False
                else:
                    in_non_dep_toml_sec = False
                    in_dep_toml_sec = False
                continue

            if hardened and in_non_dep_toml_sec:
                continue

            m = PYPROJECT_DEP_RE.match(text)
            if m:
                inner_q = text.strip().strip(",").strip().strip("\"'")
                if hardened:
                    # Reject PyPI classifiers ("Programming Language :: ..."), pytest markers ("slow: ..."), ruff codes ("UP046")
                    if " :: " in inner_q or ": " in inner_q or RUFF_RULE_RE.match(inner_q):
                        continue
                    # Reject dotted module paths or arbitrary strings lacking PEP 508 operators unless inside dependency section
                    if not PEP508_OPERATOR_RE.search(inner_q) and ("." in inner_q or not in_dep_toml_sec):
                        continue
                name = m.group("name").lower()
                if name not in {"python", "requires-python", "build-system"}:
                    deps.append(ParsedDependency(eco, name, m.group("spec") or "", ln, hs, he, text))
                continue

            m2 = POETRY_DEP_RE.match(text)
            if m2:
                raw_name = m2.group("name")
                name = raw_name.lower()
                spec_val = m2.group("spec").strip()
                if hardened:
                    if raw_name in PYPROJECT_NON_DEP_KEYS or name in PYPROJECT_NON_DEP_KEYS:
                        continue
                    if not POETRY_VALID_SPEC_RE.match(spec_val):
                        continue
                else:
                    if name in {"python", "name", "version", "description", "license", "readme", "requires-python"}:
                        continue
                deps.append(ParsedDependency(eco, name, spec_val, ln, hs, he, text))
        return deps

    if base == "go.mod":
        for ln, hs, he, text in lines:
            m = GOMOD_REQ_RE.match(text)
            if m:
                deps.append(ParsedDependency(eco, m.group("name"), m.group("spec"), ln, hs, he, text))
        return deps

    if base == "cargo.toml":
        in_non_dep_cargo_sec = False
        for ln, hs, he, text in lines:
            s = text.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("["):
                sec = s.lower()
                in_non_dep_cargo_sec = any(
                    tok in sec for tok in ("[package", "[lib", "[[bin", "[[test", "[[bench", "[[example", "[lints", "[profile", "[features", "[workspace.package", "[workspace.lints")
                )
                continue
            if hardened and in_non_dep_cargo_sec:
                continue
            m = CARGO_DEP_RE.match(text)
            if m:
                name = m.group("name")
                spec = (m.group("spec") or m.group("spec2") or "").strip()
                if hardened:
                    if name.lower() in CARGO_NON_DEP_KEYS or spec.lower() in CARGO_LINT_VALUES:
                        continue
                    if m.group("spec") is not None and not CARGO_VALID_SPEC_RE.match(spec):
                        continue
                else:
                    if name in {"name", "version", "edition", "authors", "description", "license", "repository", "readme"}:
                        continue
                deps.append(ParsedDependency(eco, name, spec, ln, hs, he, text))
        return deps

    if base in {"build.gradle", "build.gradle.kts"}:
        for ln, hs, he, text in lines:
            m = GRADLE_DEP_RE.search(text)
            if m:
                deps.append(ParsedDependency(eco, m.group("name"), m.group("spec"), ln, hs, he, text))
        return deps

    if base == "gemfile":
        for ln, hs, he, text in lines:
            m = GEMFILE_DEP_RE.match(text)
            if m:
                deps.append(ParsedDependency(eco, m.group("name"), m.group("spec") or "", ln, hs, he, text))
        return deps

    if base == "pom.xml":
        # Collect simple artifactId + version within the same hunk
        cur_group = ""
        cur_artifact = ""
        for ln, hs, he, text in lines:
            gm = POM_GROUP_RE.search(text)
            if gm:
                cur_group = gm.group(1).strip()
            am = POM_ARTIFACT_RE.search(text)
            if am:
                cur_artifact = am.group(1).strip()
            vm = POM_VERSION_RE.search(text)
            if vm and cur_artifact:
                full = f"{cur_group}:{cur_artifact}" if cur_group else cur_artifact
                deps.append(ParsedDependency(eco, full, vm.group(1).strip(), ln, hs, he, text))
                cur_group, cur_artifact = "", ""
        return deps

    return deps


SEVERITY_ORDER = ("UNKNOWN", "LOW", "MODERATE", "HIGH", "CRITICAL")


def max_severity(labels: Iterable[str]) -> str:
    """Highest GitHub-advisory severity label among labels (UNKNOWN if none are recognised)."""
    best = 0
    for label in labels:
        lab = str(label or "").upper()
        if lab == "MEDIUM":
            lab = "MODERATE"
        if lab in SEVERITY_ORDER:
            best = max(best, SEVERITY_ORDER.index(lab))
    return SEVERITY_ORDER[best]


class ExternalLookupCache:
    """SQLite-backed cache for OSV vulnerability queries and PyPI/npm resolution."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (CACHE_DIR / "rc1_external_cache.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS registry_cache (ecosystem TEXT, package TEXT, resolved INTEGER, PRIMARY KEY (ecosystem, package))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS osv_cache (ecosystem TEXT, package TEXT, version TEXT, vulns_json TEXT, PRIMARY KEY (ecosystem, package, version))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS osv_vuln_details (id TEXT PRIMARY KEY, published TEXT, severity TEXT)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _attach_details(self, vulns: list[dict[str, str]]) -> list[dict[str, str]]:
        """Fill published date and severity from osv_vuln_details (querybatch omits both)."""
        out = []
        for v in vulns:
            row = self.conn.execute(
                "SELECT published, severity FROM osv_vuln_details WHERE id=?", (v.get("id", ""),)
            ).fetchone()
            merged = dict(v)
            if row is not None:
                merged["published"] = merged.get("published") or row[0] or ""
                merged["severity"] = row[1] or "UNKNOWN"
            out.append(merged)
        return out

    def enrich_vuln_details(self, allow_network: bool = False, max_workers: int = 16) -> int:
        """Fetch published date and GitHub-advisory severity for every cached OSV id lacking details."""
        if not allow_network:
            return 0
        ids: set[str] = set()
        for (vj,) in self.conn.execute("SELECT vulns_json FROM osv_cache"):
            ids.update(v.get("id", "") for v in json.loads(vj) if v.get("id"))
        have = {r[0] for r in self.conn.execute("SELECT id FROM osv_vuln_details")}
        missing = sorted(ids - have)
        if not missing:
            return 0

        def _fetch(vid: str) -> tuple[str, str, str] | None:
            for _attempt in range(3):
                try:
                    resp = requests.get(f"https://api.osv.dev/v1/vulns/{vid}", timeout=20)
                    if resp.status_code == 200:
                        data = resp.json()
                        sev = str((data.get("database_specific") or {}).get("severity") or "UNKNOWN").upper()
                        return vid, str(data.get("published") or ""), sev
                    if resp.status_code == 404:
                        return vid, "", "UNKNOWN"
                except requests.RequestException:
                    continue
            return None

        stored = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_fetch, missing):
                if res is None:
                    continue
                self.conn.execute("INSERT OR REPLACE INTO osv_vuln_details VALUES (?, ?, ?)", res)
                stored += 1
        self.conn.commit()
        return stored

    def check_package_exists(self, ecosystem: str, package: str, allow_network: bool = False) -> bool | None:
        key_pkg = package.lower()
        row = self.conn.execute(
            "SELECT resolved FROM registry_cache WHERE ecosystem=? AND package=?",
            (ecosystem, key_pkg),
        ).fetchone()
        if row is not None:
            return bool(row[0])
        if not allow_network:
            return None

        resolved: bool | None = None
        try:
            if ecosystem == "PyPI":
                resp = requests.get(f"https://pypi.org/pypi/{package}/json", timeout=5)
                if resp.status_code == 200:
                    resolved = True
                elif resp.status_code == 404:
                    resolved = False
            elif ecosystem == "npm":
                resp = requests.get(f"https://registry.npmjs.org/{package}", timeout=5)
                if resp.status_code == 200:
                    resolved = True
                elif resp.status_code == 404:
                    resolved = False
        except requests.RequestException:
            resolved = None

        if resolved is not None:
            self.conn.execute(
                "INSERT OR REPLACE INTO registry_cache (ecosystem, package, resolved) VALUES (?, ?, ?)",
                (ecosystem, key_pkg, int(resolved)),
            )
            self.conn.commit()
        return resolved

    def query_osv_batch(
        self,
        queries: list[tuple[str, str, str]],
        allow_network: bool = False,
    ) -> dict[tuple[str, str, str], list[dict[str, str]]]:
        """Batch-query OSV.dev with SQLite caching. Returns list of {id, published} dicts per key."""
        out: dict[tuple[str, str, str], list[dict[str, str]]] = {}
        missing: list[tuple[str, str, str]] = []
        for eco, pkg, ver in set(queries):
            if eco == "unknown" or not ver:
                continue
            row = self.conn.execute(
                "SELECT vulns_json FROM osv_cache WHERE ecosystem=? AND package=? AND version=?",
                (eco, pkg, ver),
            ).fetchone()
            if row is not None:
                out[(eco, pkg, ver)] = self._attach_details(json.loads(row[0]))
            else:
                missing.append((eco, pkg, ver))

        if allow_network and missing:
            for i in range(0, len(missing), 500):
                chunk = missing[i : i + 500]
                payload = {
                    "queries": [
                        {"package": {"ecosystem": eco, "name": pkg}, "version": ver}
                        for eco, pkg, ver in chunk
                    ]
                }
                for _attempt in range(2):
                    try:
                        resp = requests.post("https://api.osv.dev/v1/querybatch", json=payload, timeout=30)
                        if resp.status_code == 200:
                            results = resp.json().get("results", [])
                            for key, res in zip(chunk, results):
                                vulns = [
                                    {"id": v.get("id", ""), "published": v.get("published", "")}
                                    for v in res.get("vulns", [])
                                ]
                                out[key] = self._attach_details(vulns)
                                self.conn.execute(
                                    "INSERT OR REPLACE INTO osv_cache (ecosystem, package, version, vulns_json) VALUES (?, ?, ?, ?)",
                                    (key[0], key[1], key[2], json.dumps(vulns)),
                                )
                            self.conn.commit()
                            break
                    except requests.RequestException:
                        continue
        return out


def detect_rc1_for_pr(
    pr_id: int,
    file_diffs: list[FileDiff],
    pr_created_at: str = "",
    cache: ExternalLookupCache | None = None,
    allow_network_registry: bool = False,
    allow_network_osv: bool = False,
    include_candidates: bool = True,
    hardened: bool = True,
) -> list[Detection]:
    """Detect RC1 dependency and supply-chain risk indicators across a PR's file diffs."""
    detections: list[Detection] = []
    has_lockfile_change = any(is_lockfile_path(fd.filename) for fd in file_diffs)

    osv_candidates: list[tuple[str, ParsedDependency, str]] = []
    manifest_changed_for_d3: list[tuple[str, int, int, int, str]] = []

    for fd in file_diffs:
        if is_vendor_or_generated_path(fd.filename) or not is_manifest_path(fd.filename):
            continue
        if hardened and any(seg in normalize_path(fd.filename).lower() for seg in ("/fixtures/", "/testdata/", "/test_data/", "/resources/")):
            continue

        added_tuples: list[tuple[int, int, int, str]] = []
        removed_tuples: list[tuple[int, int, int, str]] = []
        for h in fd.hunks:
            for ln in h.added_lines:
                added_tuples.append((ln.new_lineno or h.new_start, h.new_start, h.new_end, ln.content))
            for ln in h.removed_lines:
                removed_tuples.append((ln.old_lineno or h.old_start, h.new_start, h.new_end, ln.content))

        added_deps = _parse_manifest_lines(fd.filename, added_tuples, hardened=hardened)
        removed_deps = _parse_manifest_lines(fd.filename, removed_tuples, hardened=hardened)
        removed_by_name = {d.name.lower(): d for d in removed_deps}

        file_triggered_dep_change = False

        for dep in added_deps:
            prev = removed_by_name.get(dep.name.lower())
            is_new = prev is None
            spec_changed = prev is not None and prev.spec != dep.spec

            if is_new or spec_changed:
                file_triggered_dep_change = True

            # D1: New direct dependency added
            if is_new:
                detections.append(
                    Detection.make(
                        "D1",
                        pr_id,
                        fd.filename,
                        dep.line_no,
                        dep.hunk_start,
                        dep.hunk_end,
                        dep.raw_line.strip(),
                        metadata={"ecosystem": dep.ecosystem, "package": dep.name, "spec": dep.spec},
                    )
                )

            # D2: Unpinned or floating version introduced
            if is_unpinned_spec(dep.ecosystem, dep.spec):
                was_already_unpinned = prev is not None and is_unpinned_spec(prev.ecosystem, prev.spec)
                if not was_already_unpinned:
                    detections.append(
                        Detection.make(
                            "D2",
                            pr_id,
                            fd.filename,
                            dep.line_no,
                            dep.hunk_start,
                            dep.hunk_end,
                            dep.raw_line.strip(),
                            metadata={"ecosystem": dep.ecosystem, "package": dep.name, "spec": dep.spec},
                        )
                    )

            # D6: Non-default source (candidate)
            if include_candidates and NON_DEFAULT_SOURCE_RE.search(dep.raw_line):
                detections.append(
                    Detection.make(
                        "D6",
                        pr_id,
                        fd.filename,
                        dep.line_no,
                        dep.hunk_start,
                        dep.hunk_end,
                        dep.raw_line.strip(),
                        metadata={"ecosystem": dep.ecosystem, "package": dep.name},
                    )
                )

            # D4: Non-resolving package (candidate, optional registry lookup)
            if include_candidates and is_new and cache is not None and dep.ecosystem in {"PyPI", "npm"}:
                resolved = cache.check_package_exists(dep.ecosystem, dep.name, allow_network=allow_network_registry)
                if resolved is False:
                    detections.append(
                        Detection.make(
                            "D4",
                            pr_id,
                            fd.filename,
                            dep.line_no,
                            dep.hunk_start,
                            dep.hunk_end,
                            dep.raw_line.strip(),
                            metadata={"ecosystem": dep.ecosystem, "package": dep.name},
                        )
                    )

            # D7 candidate: collect pinned versions for batch OSV lookup
            exact_ver = extract_exact_version(dep.ecosystem, dep.spec)
            if exact_ver and (is_new or spec_changed):
                osv_candidates.append((fd.filename, dep, exact_ver))

        # Catch --index-url / --extra-index-url lines in requirements.txt not matched as a package
        if include_candidates and fd.filename.lower().endswith(".txt"):
            for ln, hs, he, text in added_tuples:
                if re.search(r"--(?:extra-)?index-url\s+", text, re.IGNORECASE):
                    detections.append(
                        Detection.make(
                            "D6",
                            pr_id,
                            fd.filename,
                            ln,
                            hs,
                            he,
                            text.strip(),
                            metadata={"ecosystem": "PyPI"},
                        )
                    )

        if file_triggered_dep_change and added_deps:
            first_dep = added_deps[0]
            manifest_changed_for_d3.append(
                (fd.filename, first_dep.line_no, first_dep.hunk_start, first_dep.hunk_end, first_dep.raw_line.strip())
            )

    # D3: Manifest changed without lockfile update
    if manifest_changed_for_d3 and not has_lockfile_change:
        for fname, ln, hs, he, snippet in manifest_changed_for_d3:
            detections.append(
                Detection.make(
                    "D3",
                    pr_id,
                    fname,
                    ln,
                    hs,
                    he,
                    snippet,
                    metadata={"reason": "manifest_changed_without_lockfile"},
                )
            )

    # D7: OSV vulnerability check. Hardened mode counts only advisories published on or before the
    # PR creation date; later-disclosed or undated advisories are emitted as D7L (not frozen).
    if osv_candidates and cache is not None:
        queries = [(dep.ecosystem, dep.name, ver) for _fname, dep, ver in osv_candidates]
        osv_results = cache.query_osv_batch(queries, allow_network=allow_network_osv)
        cutoff_date = pr_created_at[:10] if pr_created_at else ""
        for fname, dep, ver in osv_candidates:
            vulns = osv_results.get((dep.ecosystem, dep.name, ver), [])
            active: list[dict[str, str]] = []
            later: list[dict[str, str]] = []
            for v in vulns:
                pub = (v.get("published") or "")[:10]
                if hardened:
                    known = bool(pub) and (not cutoff_date or pub <= cutoff_date)
                else:
                    known = not cutoff_date or not pub or pub <= cutoff_date
                (active if known else later).append(v)
            base_meta = {"ecosystem": dep.ecosystem, "package": dep.name, "version": ver}
            if active:
                detections.append(
                    Detection.make(
                        "D7",
                        pr_id,
                        fname,
                        dep.line_no,
                        dep.hunk_start,
                        dep.hunk_end,
                        dep.raw_line.strip(),
                        metadata={
                            **base_meta,
                            "vulns": ",".join(v.get("id", "") for v in active[:5]),
                            "max_severity": max_severity(v.get("severity", "UNKNOWN") for v in active),
                        },
                    )
                )
            elif later and hardened:
                detections.append(
                    Detection.make(
                        "D7L",
                        pr_id,
                        fname,
                        dep.line_no,
                        dep.hunk_start,
                        dep.hunk_end,
                        dep.raw_line.strip(),
                        metadata={
                            **base_meta,
                            "vulns": ",".join(v.get("id", "") for v in later[:5]),
                            "timing": "later" if any(v.get("published") for v in later) else "undated",
                        },
                    )
                )

    return detections

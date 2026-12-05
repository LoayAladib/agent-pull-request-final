"""Unit tests for all RC1-RC5 risk detectors and 'introduced, not merely present' semantics."""

from pathlib import Path

from risk_escape.config import PipelineConfig
from risk_escape.data.diff_parser import FileDiff, parse_patch_hunks
from risk_escape.detectors.rc1_deps import ExternalLookupCache
from risk_escape.detectors.runner import scan_pr_diffs


def _fd(filename: str, patch: str, status: str = "modified") -> FileDiff:
    hunks = parse_patch_hunks(patch)
    return FileDiff(filename=filename, status=status, hunks=hunks)


def test_rc1_d1_d2_d3_and_not_already_unpinned():
    # requests updated from unpinned >=2.28 to >=2.31 -> NOT D1, NOT D2;
    # boto3 newly added unpinned -> D1 and D2; no lockfile -> D3
    patch = """@@ -1,2 +1,3 @@
-requests>=2.28.0
+requests>=2.31.0
+boto3^=1.0
 pytest==8.0.0"""
    # Use clean requirements syntax
    patch = """@@ -1,2 +1,3 @@
-requests>=2.28.0
+requests>=2.31.0
+boto3>=1.34.0
 pytest==8.0.0"""
    hits = scan_pr_diffs(1, [_fd("requirements.txt", patch)])
    ids = [h.indicator_id for h in hits]
    assert ids.count("D1") == 1
    assert ids.count("D2") == 1
    assert ids.count("D3") == 1
    d1 = next(h for h in hits if h.indicator_id == "D1")
    assert d1.metadata["package"] == "boto3"


def test_rc1_lockfile_suppresses_d3():
    pkg_patch = """@@ -10,2 +10,3 @@
   "dependencies": {
+    "lodash": "^4.17.21",
     "express": "4.18.2"
   }"""
    lock_patch = """@@ -1,1 +1,2 @@
+  "lodash": {}"""
    hits = scan_pr_diffs(2, [_fd("package.json", pkg_patch), _fd("package-lock.json", lock_patch)])
    ids = {h.indicator_id for h in hits}
    assert "D1" in ids and "D2" in ids
    assert "D3" not in ids


def test_rc1_d7_osv_cache_temporal(tmp_path: Path):
    cache = ExternalLookupCache(db_path=tmp_path / "cache.sqlite")
    cache.conn.execute(
        "INSERT INTO osv_cache VALUES (?, ?, ?, ?)",
        (
            "PyPI",
            "urllib3",
            "1.26.4",
            '[{"id": "GHSA-old", "published": "2023-05-01T00:00:00Z"}, {"id": "GHSA-future", "published": "2026-01-01T00:00:00Z"}]',
        ),
    )
    cache.conn.commit()
    patch = """@@ -1,1 +1,2 @@
+urllib3==1.26.4"""
    hits = scan_pr_diffs(3, [_fd("requirements.txt", patch)], pr_created_at="2025-06-01T00:00:00Z", cache=cache)
    d7 = [h for h in hits if h.indicator_id == "D7"]
    assert len(d7) == 1
    assert d7[0].metadata["vulns"] == "GHSA-old"
    cache.close()


def _d7_hits(tmp_path: Path, vulns_json: str, details: list[tuple[str, str, str]] = ()) -> list:
    cache = ExternalLookupCache(db_path=tmp_path / "cache.sqlite")
    cache.conn.execute("INSERT INTO osv_cache VALUES (?, ?, ?, ?)", ("PyPI", "urllib3", "1.26.4", vulns_json))
    for row in details:
        cache.conn.execute("INSERT INTO osv_vuln_details VALUES (?, ?, ?)", row)
    cache.conn.commit()
    patch = """@@ -1,1 +1,2 @@
+urllib3==1.26.4"""
    hits = scan_pr_diffs(
        4, [_fd("requirements.txt", patch)], pr_created_at="2025-06-01T00:00:00Z", cache=cache, include_candidates=True
    )
    cache.close()
    return hits


def test_rc1_d7_undated_advisory_is_not_counted_as_known(tmp_path: Path):
    hits = _d7_hits(tmp_path, '[{"id": "GHSA-nodate", "published": ""}]')
    assert not [h for h in hits if h.indicator_id == "D7"]
    later = [h for h in hits if h.indicator_id == "D7L"]
    assert len(later) == 1 and later[0].metadata["timing"] == "undated"


def test_rc1_d7_uses_enriched_dates_and_severity(tmp_path: Path):
    hits = _d7_hits(
        tmp_path,
        '[{"id": "GHSA-a", "published": ""}, {"id": "GHSA-b", "published": ""}, {"id": "GHSA-c", "published": ""}]',
        details=[
            ("GHSA-a", "2024-01-01T00:00:00Z", "MODERATE"),
            ("GHSA-b", "2025-03-01T00:00:00Z", "HIGH"),
            ("GHSA-c", "2026-02-01T00:00:00Z", "CRITICAL"),
        ],
    )
    d7 = [h for h in hits if h.indicator_id == "D7"]
    assert len(d7) == 1
    assert d7[0].metadata["vulns"] == "GHSA-a,GHSA-b"
    assert d7[0].metadata["max_severity"] == "HIGH"


def test_rc1_d7_later_disclosed_only_is_d7l(tmp_path: Path):
    hits = _d7_hits(
        tmp_path,
        '[{"id": "GHSA-c", "published": ""}]',
        details=[("GHSA-c", "2026-02-01T00:00:00Z", "CRITICAL")],
    )
    assert not [h for h in hits if h.indicator_id == "D7"]
    later = [h for h in hits if h.indicator_id == "D7L"]
    assert len(later) == 1 and later[0].metadata["timing"] == "later"


def test_max_severity_ordering():
    from risk_escape.detectors.rc1_deps import max_severity

    assert max_severity(["LOW", "CRITICAL", "MODERATE"]) == "CRITICAL"
    assert max_severity(["medium"]) == "MODERATE"
    assert max_severity([]) == "UNKNOWN"


def test_rc2_secrets_baseline_vs_hardened():
    placeholder_patch = """@@ -1,1 +1,2 @@
+OPENAI_API_KEY = "sk-example_placeholder_key_1234567890"
+AWS_KEY = "AKIAIOSFODNN7EXAMPLE" """
    env_example = _fd(".env.example", "@@ -0,0 +1,1 @@\n+SECRET=changeme_value_here", status="added")
    real_patch = _fd("src/config.py", "@@ -1,1 +1,2 @@\n+AWS_ACCESS = 'AKIAQ7X9K2M4N8P1Q3R5'")

    hard_hits = scan_pr_diffs(
        4,
        [_fd("docs/guide.md", placeholder_patch), env_example, real_patch],
        config=PipelineConfig(hardened_rc2_secrets=True),
    )
    assert len(hard_hits) == 1
    assert hard_hits[0].indicator_id == "S1"
    assert hard_hits[0].file_path == "src/config.py"

    base_hits = scan_pr_diffs(
        4,
        [_fd("docs/guide.md", placeholder_patch), env_example, real_patch],
        config=PipelineConfig(hardened_rc2_secrets=False),
    )
    assert len(base_hits) >= 3  # baseline flags docs + .env.example too


def test_rc3_cicd_w1_w3():
    wf = (
        "@@ -1,5 +1,8 @@\n"
        " permissions:\n"
        "   contents: read\n"
        "+  packages: write\n"
        " steps:\n"
        "-  - uses: actions/checkout@b4ffde65f46336ab88eb53be808477a3936bae11\n"
        "+  - uses: actions/checkout@v4\n"
        "+  - uses: actions/setup-node@b4ffde65f46336ab88eb53be808477a3936bae11\n"
    )
    hits = scan_pr_diffs(5, [_fd(".github/workflows/ci.yml", wf)])
    ids = [h.indicator_id for h in hits]
    assert ids == ["W1", "W3"]


def test_rc4_and_rc5_candidates():
    code = (
        "@@ -1,2 +1,5 @@\n"
        "+x = eval(user_input)  # noqa: S307\n"
        "+@pytest.mark.skip(reason=\"flaky\")\n"
        "+def test_something():\n"
        "+    pass\n"
    )
    frozen_only = scan_pr_diffs(6, [_fd("app/handler.py", code)], include_candidates=False)
    assert {h.indicator_id for h in frozen_only} == {"C1", "C2"}

    with_cand = scan_pr_diffs(6, [_fd("app/handler.py", code)], include_candidates=True)
    assert {h.indicator_id for h in with_cand} == {"C1", "C2", "P2"}


def test_phase2_manifest_and_test_path_false_positive_fixes():
    # Real Phase 1 baseline false positives that Phase 2 hardened parsers & path rules must suppress
    pyproject_noise = (
        "@@ -1,2 +1,9 @@\n"
        "+[tool.ruff]\n"
        "+line-ending = \"auto\"\n"
        "+[tool.pytest.ini_options]\n"
        "+markers = [\n"
        "+  \"perf: Performance tests\",\n"
        "+]\n"
        "+\"Programming Language :: Python :: 3\",\n"
        "+\"UP046\",\n"
        "+\"src.interface\",\n"
    )
    cargo_noise = (
        "@@ -1,2 +1,6 @@\n"
        "+[[bin]]\n"
        "+path = \"src/lib.rs\"\n"
        "+[lints.clippy]\n"
        "+fallible_impl_from = \"warn\"\n"
        "+homepage = \"https://github.com/org/repo\"\n"
    )
    pkg_noise = (
        "@@ -1,2 +1,5 @@\n"
        "+  \"label\": \"HTTP File Generator\",\n"
        "+  \"repository\": {\n"
        "+    \"url\": \"git+https://github.com/org/repo.git\"\n"
        "+  }\n"
    )
    mock_pem = _fd("common/src/mock_certificates/mock_dsc.pem", "@@ -0,0 +1,1 @@\n+CERT", status="added")
    load_test_sec = _fd("backend/load-tests/configs/env.js", "@@ -1,1 +1,2 @@\n+password: \"LoadTest123!\"")
    csharp_test_sec = _fd("LiteDB.Tests/Engine/Crash_Tests.cs", "@@ -1,1 +1,2 @@\n+Password = \"46jLz5QWd5fI3m4LiL2r\"")
    lock_wf = _fd(".github/workflows/tidy.lock.yml", "@@ -1,1 +1,2 @@\n+uses: actions/checkout@v4")

    hard_hits = scan_pr_diffs(
        7,
        [
            _fd("pyproject.toml", pyproject_noise),
            _fd("Cargo.toml", cargo_noise),
            _fd("package.json", pkg_noise),
            mock_pem,
            load_test_sec,
            csharp_test_sec,
            lock_wf,
        ],
        config=PipelineConfig(),
    )
    assert hard_hits == []

    # Genuine pyproject & Cargo deps must still be detected in hardened mode
    real_pyproject = (
        "@@ -1,1 +1,3 @@\n"
        "+dependencies = [\n"
        "+  \"azure-core>=1.30.0\",\n"
        "+]"
    )
    real_cargo = "@@ -1,1 +1,2 @@\n+anyhow = \"1.0\""
    real_hits = scan_pr_diffs(
        8,
        [_fd("pyproject.toml", real_pyproject), _fd("Cargo.toml", real_cargo)],
        config=PipelineConfig(),
    )
    assert {h.indicator_id for h in real_hits} == {"D1", "D2", "D3"}

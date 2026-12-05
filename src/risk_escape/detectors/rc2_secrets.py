"""RC2: Secret and credential exposure detectors (S1, S3; baseline & hardened modes)."""

from __future__ import annotations

import math
import re
from pathlib import PurePosixPath

from risk_escape.data.diff_parser import FileDiff
from risk_escape.detectors.base import (
    Detection,
    is_docs_path,
    is_test_or_fixture_path,
    is_vendor_or_generated_path,
    normalize_path,
)

HIGH_CONFIDENCE_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9]{10,13}-[0-9]{10,13}-[A-Za-z0-9]{20,}\b")),
    ("stripe_live_key", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("private_key_header", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
]

GENERIC_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|client[_-]?secret|password|passwd|jwt[_-]?secret)\b\s*[:=]\s*["'](?P<val>[^"'\s]{12,})["']"""
)

PLACEHOLDER_SUBSTRINGS = (
    "example",
    "sample",
    "dummy",
    "placeholder",
    "changeme",
    "change_me",
    "replace_me",
    "your_",
    "my_",
    "test_",
    "fake",
    "mock",
    "todo",
    "redacted",
    "xxxxxx",
    "000000",
    "123456",
    "abcdef",
)

SENSITIVE_FILENAME_RE = re.compile(
    r"(?:^\.env(?:\..*)?$|.*\.(?:pem|key|p12|pfx|jks|pkcs12)$|^id_(?:rsa|dsa|ecdsa|ed25519)$|^credentials\.json$|^\.npmrc$|^\.pypirc$)",
    re.IGNORECASE,
)
SAFE_ENV_TEMPLATE_RE = re.compile(
    r"^\.env\.(?:example|sample|template|dist|defaults|schema|test|ci|demo)$",
    re.IGNORECASE,
)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _looks_like_placeholder(val: str, line: str) -> bool:
    low_val = val.lower()
    low_line = line.lower()
    if any(tok in low_val for tok in PLACEHOLDER_SUBSTRINGS):
        return True
    if val.startswith(("${", "${{", "$", "<", "{{", "%")):
        return True
    if "process.env" in low_line or "os.environ" in low_line or "os.getenv" in low_line:
        return True
    if len(set(val)) <= 4:
        return True
    return False


def detect_rc2_for_pr(
    pr_id: int,
    file_diffs: list[FileDiff],
    hardened: bool = True,
    extended_test_paths: bool = True,
) -> list[Detection]:
    """Detect RC2 secret and credential exposure indicators (S1, S3)."""
    detections: list[Detection] = []

    for fd in file_diffs:
        if is_vendor_or_generated_path(fd.filename) or is_test_or_fixture_path(fd.filename, extended=extended_test_paths):
            continue
        if hardened and is_docs_path(fd.filename):
            continue

        norm = normalize_path(fd.filename)
        base = PurePosixPath(norm).name

        # S3: Key or .env-class file added
        if fd.is_added_file and SENSITIVE_FILENAME_RE.match(base):
            if not (hardened and SAFE_ENV_TEMPLATE_RE.match(base)):
                hs = fd.hunks[0].new_start if fd.hunks else 1
                he = fd.hunks[0].new_end if fd.hunks else 1
                detections.append(
                    Detection.make(
                        "S3",
                        pr_id,
                        fd.filename,
                        hs,
                        hs,
                        he,
                        f"added sensitive file: {fd.filename}",
                        metadata={"filename": base},
                    )
                )

        # S1: Candidate secret in added lines
        for h in fd.hunks:
            for ln in h.added_lines:
                text = ln.content
                stripped = text.strip()
                if not stripped:
                    continue
                if hardened and stripped.startswith(("#", "//", "*", "<!--")):
                    # Skip documentation comments except actual private key headers
                    if "BEGIN" not in text:
                        continue
                if hardened and ("pragma: allowlist secret" in text.lower() or ("BEGIN" in text and "..." in text)):
                    continue

                matched_rule: str | None = None
                matched_val = ""
                for rule_name, pat in HIGH_CONFIDENCE_SECRET_PATTERNS:
                    m = pat.search(text)
                    if m:
                        candidate = m.group(0)
                        if hardened and rule_name != "private_key_header" and _looks_like_placeholder(candidate, text):
                            continue
                        matched_rule = rule_name
                        matched_val = candidate
                        break

                if matched_rule is None:
                    gm = GENERIC_SECRET_ASSIGN_RE.search(text)
                    if gm:
                        val = gm.group("val")
                        if hardened:
                            if _looks_like_placeholder(val, text) or shannon_entropy(val) < 3.4:
                                continue
                        matched_rule = "generic_secret_assignment"
                        matched_val = val

                if matched_rule is not None:
                    detections.append(
                        Detection.make(
                            "S1",
                            pr_id,
                            fd.filename,
                            ln.new_lineno or h.new_start,
                            h.new_start,
                            h.new_end,
                            stripped,
                            metadata={"rule": matched_rule, "length": str(len(matched_val))},
                        )
                    )

    return detections

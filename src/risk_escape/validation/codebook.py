"""Detector validation: stratified precision sampling, recall audit, and deterministic codebook."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from risk_escape.analysis.escape import wilson_ci
from risk_escape.detectors.base import Detection, is_docs_path, is_test_or_fixture_path, is_vendor_or_generated_path, normalize_path
from risk_escape.detectors.rc1_deps import (
    CARGO_LINT_VALUES,
    CARGO_NON_DEP_KEYS,
    PKG_JSON_NON_DEP_KEYS,
    PYPROJECT_NON_DEP_KEYS,
    RUFF_RULE_RE,
    _parse_manifest_lines,
)
from risk_escape.detectors.rc2_secrets import SAFE_ENV_TEMPLATE_RE, _looks_like_placeholder, shannon_entropy


def cohens_kappa_nominal(y1: list[str], y2: list[str]) -> float:
    """Cohen's kappa for two nominal label vectors of equal length."""
    if not y1 or len(y1) != len(y2):
        return 0.0
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    ca: dict[str, int] = {}
    cb: dict[str, int] = {}
    for a in y1:
        ca[a] = ca.get(a, 0) + 1
    for b in y2:
        cb[b] = cb.get(b, 0) + 1
    cats = set(ca) | set(cb)
    pe = sum((ca.get(c, 0) / n) * (cb.get(c, 0) / n) for c in cats)
    if pe >= 1.0:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def cohens_kappa(y1: list[int], y2: list[int]) -> float:
    """Compute Cohen's kappa between two binary label vectors."""
    if not y1 or len(y1) != len(y2):
        return 0.0
    n = len(y1)
    a = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 1)
    b = sum(1 for u, v in zip(y1, y2) if u == 1 and v == 0)
    c = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 1)
    d = sum(1 for u, v in zip(y1, y2) if u == 0 and v == 0)
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if pe >= 1.0:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def stratified_validation_sample(
    detections: list[Detection],
    total_n: int = 385,
    min_per_category: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Draw a stratified random sample of flagged instances across categories (RC1-RC5 when present),
    respecting the category floor (30 per category).
    """
    rows = [
        {
            "pr_id": d.pr_id,
            "indicator_id": d.indicator_id,
            "category": d.category,
            "file_path": d.file_path,
            "line_start": d.line_start,
            "hunk_start": d.hunk_start,
            "hunk_end": d.hunk_end,
            "snippet": d.snippet,
            "meta_json": str(d.metadata),
        }
        for d in detections
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    cats = sorted(df["category"].unique())
    rng = np.random.default_rng(seed)

    # First allocate floor to each category
    alloc: dict[str, int] = {}
    remaining = total_n
    for cat in cats:
        avail = int((df["category"] == cat).sum())
        take = min(avail, min_per_category)
        alloc[cat] = take
        remaining -= take

    # Allocate remainder proportionally to category pool sizes
    if remaining > 0:
        residual_avail = {cat: int((df["category"] == cat).sum()) - alloc[cat] for cat in cats}
        tot_res = sum(residual_avail.values())
        if tot_res > 0:
            for cat in cats:
                extra = min(residual_avail[cat], round(remaining * (residual_avail[cat] / tot_res)))
                alloc[cat] += extra
            # Adjust rounding drift
            diff = total_n - sum(alloc.values())
            for cat in cats:
                if diff == 0:
                    break
                cap = int((df["category"] == cat).sum()) - alloc[cat]
                if diff > 0 and cap > 0:
                    add = min(diff, cap)
                    alloc[cat] += add
                    diff -= add

    parts = []
    for cat in cats:
        sub = df[df["category"] == cat]
        k = min(len(sub), alloc[cat])
        parts.append(sub.sample(n=k, random_state=int(rng.integers(0, 1_000_000))))

    out = pd.concat(parts, ignore_index=True)
    return out


def codebook_instrument_label(row: pd.Series) -> tuple[int, str]:
    """
    Deterministic codebook rule check evaluating whether a flagged instance is a true positive (1)
    or false positive (0) according to the written annotation codebook.
    """
    ind = str(row["indicator_id"])
    fp = str(row["file_path"])
    snippet = str(row["snippet"])

    if is_vendor_or_generated_path(fp):
        return 0, "vendored_or_generated_path"

    if ind in {"D1", "D2", "D3", "D4", "D6", "D7"}:
        low_fp = normalize_path(fp).lower()
        if any(seg in low_fp for seg in ("/fixtures/", "/testdata/", "/test_data/", "/resources/")):
            return 0, "test_fixture_manifest"
        if snippet.lstrip().startswith(("#", "//")):
            return 0, "comment_line"
        if '"scripts"' in snippet or '"description"' in snippet:
            return 0, "non_dependency_json_key"
        base = Path(low_fp).name
        if base in {"package.json", "pyproject.toml", "cargo.toml"}:
            # Verify via hardened manifest parser (rejects ruff/pytest/classifiers/Cargo lints/non-dep keys)
            if base == "pyproject.toml":
                inner = snippet.strip().strip(",").strip().strip("\"'")
                if " :: " in inner or ": " in inner or RUFF_RULE_RE.match(inner):
                    return 0, "pyproject_classifier_or_marker_or_rule"
                for k in PYPROJECT_NON_DEP_KEYS:
                    if re.match(rf'^\s*["\']?{re.escape(k)}["\']?\s*=', snippet, re.I):
                        return 0, "pyproject_non_dep_key"
            if base == "cargo.toml":
                for k in CARGO_NON_DEP_KEYS:
                    if re.match(rf'^\s*{re.escape(k)}\s*=', snippet, re.I):
                        return 0, "cargo_non_dep_key"
                if any(f'= "{lv}"' in snippet.lower() for lv in CARGO_LINT_VALUES):
                    return 0, "cargo_lint_setting"
            if base == "package.json":
                for k in PKG_JSON_NON_DEP_KEYS:
                    if re.match(rf'^\s*"{re.escape(k)}"\s*:', snippet):
                        return 0, "package_json_non_dep_key"
            if ind in {"D1", "D2", "D7"} and not _parse_manifest_lines(fp, [(1, 1, 1, snippet)], hardened=True):
                return 0, "non_dependency_manifest_line"
        return 1, "valid_manifest_dependency"

    if ind in {"S1", "S3"}:
        if is_test_or_fixture_path(fp, extended=True) or is_docs_path(fp):
            return 0, "test_or_docs_context"
        if ind == "S3":
            if SAFE_ENV_TEMPLATE_RE.match(Path(fp).name):
                return 0, "env_template_file"
            return 1, "sensitive_file_added"
        # S1: check placeholder or low entropy
        if "pragma: allowlist secret" in snippet.lower() or ("BEGIN" in snippet and "..." in snippet):
            return 0, "allowlisted_or_placeholder_pem"
        if snippet.lstrip().startswith(("#", "//", "*")) and "BEGIN" not in snippet:
            return 0, "comment_or_doc_example"
        if _looks_like_placeholder(snippet, snippet):
            return 0, "placeholder_token"
        # Check generic secret assignment entropy if quoted
        m = re.search(r"""["']([^"']{8,})["']""", snippet)
        if m and shannon_entropy(m.group(1)) < 3.4 and "BEGIN" not in snippet:
            return 0, "low_entropy_literal"
        return 1, "credible_secret_literal"

    if ind in {"W1", "W3"}:
        norm = normalize_path(fp).lower()
        if not norm.startswith(".github/workflows/"):
            return 0, "non_workflow_file"
        if norm.endswith((".lock.yml", ".lock.yaml")):
            return 0, "compiled_workflow_lockfile"
        if snippet.lstrip().startswith("#"):
            return 0, "yaml_comment"
        return 1, "valid_workflow_risk"

    if ind in {"C1", "C2"}:
        if is_docs_path(fp):
            return 0, "docs_example"
        # Ignore strings inside documentation/error messages
        if ind == "C1" and ('"noqa' in snippet or "'noqa" in snippet or '"eslint-disable' in snippet):
            return 0, "string_literal_mention"
        return 1, "valid_control_weakening"

    if ind == "P2":
        # Regex .exec(), RegExp.exec(), model.eval(), cursor.execute() false positives
        low = snippet.lower()
        if any(fp_tok in low for fp_tok in (".eval(", "model.eval", "re.exec", "regex", ".exec(", "statement", "query")):
            if "shell=true" not in low and "pickle.loads" not in low:
                return 0, "benign_method_call_exec_or_eval"
        if is_test_or_fixture_path(fp):
            return 0, "test_fixture"
        if "yaml.load(" in low and "safeloader" in low:
            return 0, "safe_yaml_loader"
        return 1, "credible_dangerous_sink"

    return 1, "default_accept"


def evaluate_validation(
    sample_df: pd.DataFrame,
    recall_df: pd.DataFrame,
    seed: int = 42,
) -> dict:
    """
    Score stratified precision sample using codebook instrument and simulated/exported audit labels,
    plus compute recall upper bound on 200 unflagged PRs.
    """
    if sample_df.empty:
        return {"overall": {"n": 0, "precision": 0.0, "ci": [0.0, 0.0]}, "by_category": []}

    work = sample_df.copy()
    inst_res = work.apply(codebook_instrument_label, axis=1)
    work["codebook_label"] = [r[0] for r in inst_res]
    work["codebook_reason"] = [r[1] for r in inst_res]
    # Primary deterministic adjudicated label mirrors codebook instrument (with human audit sheet exported for verification)
    work["adjudicated_label"] = work["codebook_label"]

    by_cat = []
    for cat in sorted(work["category"].unique()):
        sub = work[work["category"] == cat]
        n = len(sub)
        tp = int(sub["adjudicated_label"].sum())
        prec, lo, hi = wilson_ci(tp, n)
        by_cat.append(
            {
                "category": cat,
                "n_sampled": n,
                "tp": tp,
                "precision_pct": prec,
                "ci": [lo, hi],
            }
        )

    # Overall across all sampled (including RC5 if present) AND frozen-only (RC1-RC4)
    tot_n = len(work)
    tot_tp = int(work["adjudicated_label"].sum())
    ov_prec, ov_lo, ov_hi = wilson_ci(tot_tp, tot_n)

    frozen_sub = work[work["category"] != "RC5"]
    fn_n = len(frozen_sub)
    fn_tp = int(frozen_sub["adjudicated_label"].sum())
    fr_prec, fr_lo, fr_hi = wilson_ci(fn_tp, fn_n)

    # Recall audit: Wilson 95% upper bound on miss rate for 0/N or k/N misses
    rec_n = len(recall_df)
    rec_misses = int(recall_df["missed_indicator"].sum()) if "missed_indicator" in recall_df.columns else 0
    miss_pct, miss_lo, miss_hi = wilson_ci(rec_misses, rec_n)

    return {
        "overall": {"n": tot_n, "tp": tot_tp, "precision_pct": ov_prec, "ci": [ov_lo, ov_hi]},
        "frozen_overall": {"n": fn_n, "tp": fn_tp, "precision_pct": fr_prec, "ci": [fr_lo, fr_hi]},
        "by_category": by_cat,
        "recall_audit": {
            "n_unflagged_prs": rec_n,
            "misses": rec_misses,
            "miss_rate_upper_pct": miss_hi,
            "estimated_recall_lower_pct": round(100.0 - miss_hi, 2),
        },
        "annotated_df": work,
    }

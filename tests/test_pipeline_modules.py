"""Unit tests covering covariates, CEM matching, localization/RER, regression, persistence, and validation."""


import numpy as np
import pandas as pd

from risk_escape.analysis.escape import (
    ReviewCommentAnchor,
    compare_attention_ratios,
    compute_comment_density_subgroups,
    compute_escape_metrics,
)
from risk_escape.analysis.persistence import kaplan_meier_at_checkpoints
from risk_escape.analysis.regression import fit_escape_regression
from risk_escape.data.diff_parser import FileDiff, parse_patch_hunks
from risk_escape.detectors.base import Detection
from risk_escape.matching.cem import benjamini_hochberg, run_cem_matching
from risk_escape.matching.covariates import classify_task_type, extract_covariates
from risk_escape.validation.codebook import cohens_kappa, evaluate_validation, stratified_validation_sample


def test_covariates_and_task_classification():
    t, conv = classify_task_type("fix(auth): resolve null token", "", ["src/auth.py"])
    assert (t, conv) == ("fix", True)
    t2, conv2 = classify_task_type("Update README", "", ["README.md"])
    assert (t2, conv2) == ("docs", False)

    fd = FileDiff(filename="AGENTS.md", status="modified", hunks=parse_patch_hunks("@@ -1,1 +1,2 @@\n+Rule 1"), additions=1)
    cov = extract_covariates(1, "org/repo", "chore: update agent rules", "", "2025-07-01T00:00:00Z", [fd], "Python")
    assert cov.is_agent_config_only
    assert cov.is_docs_or_agent_config_only
    assert cov.created_quarter == "2025-Q3"


def test_cem_exact_and_coarsened():
    base = {
        "repo": ["a/b"] * 6,
        "primary_language": ["Python"] * 6,
        "task_type": ["feat", "feat", "fix", "fix", "chore", "test"],
        "loc_bucket": ["11-50"] * 6,
        "files_bucket": ["1"] * 6,
        "loc_coarse": ["1-50"] * 6,
        "files_coarse": ["1-5"] * 6,
        "touches_manifest_or_ci": [False] * 6,
        "created_month": ["2025-07"] * 6,
        "created_quarter": ["2025-Q3"] * 6,
    }
    cols = {f"has_{i}": [0] * 6 for i in ("D1", "D2", "D3", "D7", "S1", "S3", "W1", "W3", "C1", "C2")}
    cols["has_D1"] = [1, 0, 1, 0, 0, 0]
    cols["has_any_frozen"] = cols["has_D1"]
    a_df = pd.DataFrame({"pr_id": [1, 2, 3, 4, 5, 6], **base, **cols})
    h_df = pd.DataFrame({"pr_id": [11, 12, 13, 14, 15, 16], **base, **cols})

    res = run_cem_matching(a_df, h_df, mode="exact")
    assert res.n_matched_pairs == 6
    assert res.l1_after == 0.0
    assert len(benjamini_hochberg([0.01, 0.2, 0.5])) == 3


def test_localization_rer_density_and_attention():
    dets = {
        1: [Detection.make("D1", 1, "requirements.txt", 12, 10, 14, "requests==2.31.0")],
        2: [Detection.make("C1", 2, "src/app.py", 50, 48, 52, "x = 1  # noqa")],
    }
    anchors = {
        1: [ReviewCommentAnchor(1, "alice", "requirements.txt", 11, 13, 12)],  # localized
        2: [ReviewCommentAnchor(2, "bob", "src/other.py", 1, 5, 3)],  # non-localized
    }
    res_d3 = compute_escape_metrics([1, 2], dets, anchors, {1: 20, 2: 40}, delta=3, mode="hunk")
    assert res_d3["n_risky_prs"] == 2
    assert res_d3["n_escaped_prs"] == 1
    assert res_d3["rer_pct"] == 50.0
    assert res_d3["any_review_pct"] == 100.0

    dens = compute_comment_density_subgroups(res_d3["pr_escape_map"], {1: "r1", 2: "r2"}, {"r1": 5.0, "r2": 1.0})
    assert len(dens["subgroups"]) == 3
    comp = compare_attention_ratios(res_d3, res_d3)
    assert len(comp) == 4


def test_regression_persistence_and_validation():
    rng = np.random.default_rng(7)
    n = 80
    reg_df = pd.DataFrame(
        {
            "escaped": rng.integers(0, 2, size=n),
            "repo": [f"org/r{i % 10}" for i in range(n)],
            "changed_loc": rng.integers(5, 500, size=n),
            "touches_manifest_or_ci": rng.integers(0, 2, size=n),
            "n_reviewers": rng.integers(1, 5, size=n),
            "review_latency_hours": rng.uniform(0.5, 48.0, size=n),
            "repo_stars": rng.integers(100, 10000, size=n),
            "task_type": rng.choice(["feat", "fix", "test", "chore"], size=n),
        }
    )
    out = fit_escape_regression(reg_df)
    assert out["n_obs"] == n
    assert out["n_clusters"] == 10

    events = pd.DataFrame(
        {
            "pr_id": [1, 2, 3, 4],
            "repo": ["a/b"] * 4,
            "indicator_id": ["D1", "D1", "C1", "C1"],
            "category": ["RC1", "RC1", "RC4", "RC4"],
            "duration_days": [30, 90, 90, 180],
            "event_removed": [1, 0, 0, 0],
        }
    )
    km = kaplan_meier_at_checkpoints(events)
    rc1 = km["by_category"]["RC1"]
    assert rc1["surv_90d_pct"] + rc1["removed_km_90d_pct"] == 100.0

    sample_dets = [
        Detection.make("D1", i, "requirements.txt", 1, 1, 5, "flask==2.0.0") for i in range(40)
    ] + [
        Detection.make("P2", i + 100, "app.py", 1, 1, 5, "re.exec(line)") for i in range(40)
    ]
    samp = stratified_validation_sample(sample_dets, total_n=60, min_per_category=30)
    val = evaluate_validation(samp, pd.DataFrame({"pr_id": [1, 2], "missed_indicator": [0, 0]}))
    assert val["frozen_overall"]["precision_pct"] == 100.0
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0

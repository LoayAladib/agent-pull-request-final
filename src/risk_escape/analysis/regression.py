"""Repository-clustered logistic regression modeling PR-level review escape."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_escape_regression(df: pd.DataFrame) -> dict:
    """
    Fit repository-cluster robust logistic regression predicting PR escape (1/0).

    Required columns:
      escaped (0/1), repo, changed_loc, touches_manifest_or_ci,
      n_reviewers, review_latency_hours, repo_stars, task_type
    """
    work = df.copy()
    work["log_loc"] = np.log1p(work["changed_loc"].clip(lower=0))
    work["touches_manifest_ci"] = work["touches_manifest_or_ci"].astype(int)
    work["n_reviewers"] = work["n_reviewers"].clip(lower=1).astype(float)
    work["log_latency_h"] = np.log1p(work["review_latency_hours"].clip(lower=0))
    work["log_stars"] = np.log1p(work["repo_stars"].clip(lower=0))

    # Collapse task types cleanly with reference = chore/refactor
    def _task_group(t: str) -> str:
        t = str(t).lower()
        if t in {"test", "feat", "fix", "docs"}:
            return t
        return "other_ref"

    work["task_grp"] = work["task_type"].map(_task_group)
    for lvl in ("test", "feat", "fix", "docs"):
        work[f"task_{lvl}"] = (work["task_grp"] == lvl).astype(float)

    feature_cols = [
        "log_loc",
        "touches_manifest_ci",
        "n_reviewers",
        "log_latency_h",
        "log_stars",
        "task_test",
        "task_feat",
        "task_fix",
        "task_docs",
    ]
    # Drop zero-variance predictors cleanly
    active_cols = [c for c in feature_cols if work[c].nunique() > 1]

    X = sm.add_constant(work[active_cols], has_constant="add")
    y = work["escaped"].astype(float)
    groups = work["repo"].astype(str)

    model = sm.Logit(y, X)
    res = model.fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})

    labels = {
        "log_loc": "Changed LOC (log)",
        "touches_manifest_ci": "Touches manifest or CI",
        "n_reviewers": "Number of reviewers",
        "log_latency_h": "Review latency (log hours)",
        "log_stars": "Repository activity (log stars)",
        "task_test": "Task type (test vs ref)",
        "task_feat": "Task type (feat vs ref)",
        "task_fix": "Task type (fix vs ref)",
        "task_docs": "Task type (docs vs ref)",
    }

    rows = []
    conf = res.conf_int()
    for col in active_cols:
        coef = float(res.params[col])
        lo = float(conf.loc[col, 0])
        hi = float(conf.loc[col, 1])
        pval = float(res.pvalues[col])
        rows.append(
            {
                "feature": col,
                "label": labels.get(col, col),
                "coef": round(coef, 4),
                "or": round(float(np.exp(coef)), 3),
                "ci_low": round(float(np.exp(lo)), 3),
                "ci_high": round(float(np.exp(hi)), 3),
                "p_value": round(pval, 6),
            }
        )

    return {
        "n_obs": int(len(work)),
        "n_clusters": int(groups.nunique()),
        "pseudo_r2": round(float(res.prsquared), 4),
        "rows": rows,
    }

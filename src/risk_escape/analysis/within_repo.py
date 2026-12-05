"""Within-repository comparison of risk prevalence on all merged PRs (RQ1 robustness).

Logistic regression with repository fixed effects and repository-clustered standard errors,
fitted on every merged agent and human PR from repositories present in both arms. Repositories
without outcome variation carry no within-repository information and are dropped.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from risk_escape.config import FROZEN_INDICATORS
from risk_escape.matching.cem import benjamini_hochberg

COVARIATES = ("log_loc", "log_files", "touches_manifest_or_ci")


def _design(df: pd.DataFrame, exposure_cols: list[str], adjust_change: bool = True) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    for col in exposure_cols:
        x[col] = df[col].astype(float)
    parts = [x]
    if adjust_change:
        x["log_loc"] = np.log1p(df["changed_loc"].astype(float))
        x["log_files"] = np.log1p(df["files_changed"].astype(float))
        x["touches_manifest_or_ci"] = df["touches_manifest_or_ci"].astype(float)
        parts.append(pd.get_dummies(df["task_type"].astype(str), prefix="task", drop_first=True, dtype=float))
    parts.append(pd.get_dummies(df["created_quarter"].astype(str), prefix="q", drop_first=True, dtype=float))
    parts.append(pd.get_dummies(df["repo"].astype(str), prefix="repo", drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1)
    x.insert(0, "const", 1.0)
    return x.loc[:, x.std(ddof=0) > 0].assign(const=1.0)


def _fit(df: pd.DataFrame, outcome: str, exposure_cols: list[str], adjust_change: bool = True) -> dict:
    varying = df.groupby("repo")[outcome].transform(lambda s: s.nunique() > 1)
    sub = df[varying].copy()
    if sub.empty or sub[outcome].sum() < 10:
        return {"outcome": outcome, "status": "insufficient_events", "n": int(len(sub))}
    x = _design(sub, exposure_cols, adjust_change)
    y = sub[outcome].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = sm.GLM(y, x, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(sub["repo"])[0]}
            )
        except (np.linalg.LinAlgError, ValueError) as exc:
            return {"outcome": outcome, "status": f"failed: {exc}", "n": int(len(sub))}
    ci = res.conf_int()
    terms = []
    for col in exposure_cols:
        if col not in res.params.index:
            continue
        terms.append(
            {
                "term": col,
                "or": round(float(np.exp(res.params[col])), 3),
                "ci": [round(float(np.exp(ci.loc[col, 0])), 3), round(float(np.exp(ci.loc[col, 1])), 3)],
                "p": float(res.pvalues[col]),
            }
        )
    return {
        "outcome": outcome,
        "status": "ok",
        "n": int(len(sub)),
        "n_repos": int(sub["repo"].nunique()),
        "n_events": int(y.sum()),
        "terms": terms,
    }


def within_repo_prevalence(agent_df: pd.DataFrame, human_df: pd.DataFrame, agent_label_col: str = "agent") -> dict:
    """Fit the any-indicator model, per-indicator models, and a per-agent model.

    ``any_indicator_total`` adjusts only for repository and quarter, so it also captures risk that
    arises because agents make different kinds of change (size, files, manifest/CI touch, task).
    """
    shared = set(agent_df["repo"]) & set(human_df["repo"])
    a = agent_df[agent_df["repo"].isin(shared)].copy()
    h = human_df[human_df["repo"].isin(shared)].copy()
    a["is_agent"] = 1
    h["is_agent"] = 0
    h[agent_label_col] = "Human"
    cols = ["repo", "changed_loc", "files_changed", "touches_manifest_or_ci", "task_type", "created_quarter",
            "is_agent", agent_label_col, "has_any_frozen", *[f"has_{i}" for i in FROZEN_INDICATORS]]
    df = pd.concat([a[cols], h[cols]], ignore_index=True)

    out = {
        "n_agent_prs": int(len(a)),
        "n_human_prs": int(len(h)),
        "n_shared_repos": len(shared),
        "any_indicator": _fit(df, "has_any_frozen", ["is_agent"]),
        "any_indicator_total": _fit(df, "has_any_frozen", ["is_agent"], adjust_change=False),
        "per_indicator": [_fit(df, f"has_{ind}", ["is_agent"]) for ind in FROZEN_INDICATORS],
    }

    ok = [f for f in out["per_indicator"] if f.get("status") == "ok" and f.get("terms")]
    for f, p_adj in zip(ok, benjamini_hochberg([f["terms"][0]["p"] for f in ok])):
        f["terms"][0]["p_adj"] = float(p_adj)

    agents = sorted(a[agent_label_col].dropna().astype(str).unique())
    for ag in agents:
        df[f"agent_{ag}"] = (df[agent_label_col].astype(str) == ag).astype(int)
    out["per_agent_any_indicator"] = _fit(df, "has_any_frozen", [f"agent_{ag}" for ag in agents])
    return out

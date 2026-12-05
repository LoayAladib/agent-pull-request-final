"""Coarsened Exact Matching (exact and progressive coarsening) and statistical inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from risk_escape.config import FROZEN_INDICATORS, INDICATOR_NAMES


@dataclass(frozen=True)
class CEMResult:
    mode: str
    n_agent_eligible: int
    n_human_eligible: int
    n_matched_pairs: int
    n_matched_strata: int
    discarded_agent_pct: float
    l1_before: float
    l1_after: float
    overall_agent_risky_pct: float
    overall_human_risky_pct: float
    indicator_rows: list[dict]
    matched_agent_ids: list[int]
    matched_human_ids: list[int]


def compute_l1_imbalance(df_a: pd.DataFrame, df_h: pd.DataFrame, strata_cols: list[str]) -> float:
    """Compute multivariate L1 histogram imbalance across covariate strata."""
    if df_a.empty or df_h.empty:
        return 1.0
    ca = df_a.groupby(strata_cols, dropna=False).size() / len(df_a)
    ch = df_h.groupby(strata_cols, dropna=False).size() / len(df_h)
    idx = ca.index.union(ch.index)
    va = ca.reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    vh = ch.reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    return float(0.5 * np.abs(va - vh).sum())


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_rev]
        rank = rank_rev + 1
        val = min(prev, (p * m) / rank)
        adj[orig_idx] = min(1.0, val)
        prev = adj[orig_idx]
    return adj


def cliffs_delta_binary(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta for two binary (0/1) indicator vectors: P(X>Y) - P(X<Y)."""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    px = float(np.mean(x))
    py = float(np.mean(y))
    return px - py


def run_cem_matching(
    agent_df: pd.DataFrame,
    human_df: pd.DataFrame,
    indicators: Sequence[str] = FROZEN_INDICATORS,
    mode: str = "exact",
    seed: int = 42,
) -> CEMResult:
    """
    Perform 1:1 Coarsened Exact Matching between agent and human PRs.

    Modes:
      - 'exact': repo, primary_language, task_type, loc_bucket, files_bucket, touches_manifest_or_ci, created_month
      - 'coarsened_quarter': coarsens created_month -> created_quarter, loc_bucket -> loc_coarse, files_bucket -> files_coarse
      - 'coarsened_notask': further drops task_type from strata while keeping repo, language, size, manifest/CI, quarter
    """
    if mode == "exact":
        strata_cols = [
            "repo",
            "primary_language",
            "task_type",
            "loc_bucket",
            "files_bucket",
            "touches_manifest_or_ci",
            "created_month",
        ]
    elif mode == "coarsened_quarter":
        strata_cols = [
            "repo",
            "primary_language",
            "task_type",
            "loc_coarse",
            "files_coarse",
            "touches_manifest_or_ci",
            "created_quarter",
        ]
    elif mode == "coarsened_notask":
        strata_cols = [
            "repo",
            "primary_language",
            "loc_coarse",
            "files_coarse",
            "touches_manifest_or_ci",
            "created_quarter",
        ]
    else:
        raise ValueError(f"Unknown CEM mode: {mode}")

    # Restrict agent pool to repositories present in human pool (same-repository comparison)
    shared_repos = set(agent_df["repo"]).intersection(set(human_df["repo"]))
    a_pool = agent_df[agent_df["repo"].isin(shared_repos)].copy()
    h_pool = human_df[human_df["repo"].isin(shared_repos)].copy()

    l1_before = compute_l1_imbalance(a_pool, h_pool, strata_cols)

    rng = np.random.default_rng(seed)
    a_groups = {k: g.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))) for k, g in a_pool.groupby(strata_cols, dropna=False)}
    h_groups = {k: g.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))) for k, g in h_pool.groupby(strata_cols, dropna=False)}

    matched_a_parts = []
    matched_h_parts = []
    matched_strata = 0
    for key, ag in a_groups.items():
        hg = h_groups.get(key)
        if hg is None:
            continue
        k = min(len(ag), len(hg))
        if k <= 0:
            continue
        matched_strata += 1
        matched_a_parts.append(ag.iloc[:k])
        matched_h_parts.append(hg.iloc[:k])

    if matched_a_parts:
        ma = pd.concat(matched_a_parts, ignore_index=True)
        mh = pd.concat(matched_h_parts, ignore_index=True)
        l1_after = compute_l1_imbalance(ma, mh, strata_cols)
    else:
        ma = a_pool.iloc[:0].copy()
        mh = h_pool.iloc[:0].copy()
        l1_after = 1.0

    n_pairs = len(ma)
    discarded_pct = 100.0 * (1.0 - n_pairs / max(len(a_pool), 1))

    raw_pvals: list[float] = []
    rows: list[dict] = []
    for ind in indicators:
        col = f"has_{ind}"
        a_vec = ma[col].to_numpy(dtype=int) if n_pairs else np.array([], dtype=int)
        h_vec = mh[col].to_numpy(dtype=int) if n_pairs else np.array([], dtype=int)
        a_yes = int(a_vec.sum())
        h_yes = int(h_vec.sum())
        a_no = n_pairs - a_yes
        h_no = n_pairs - h_yes
        if n_pairs > 0:
            odds, pval = fisher_exact([[a_yes, a_no], [h_yes, h_no]], alternative="two-sided")
            # Haldane-Anscombe correction if any cell is 0
            if np.isinf(odds) or np.isnan(odds) or odds == 0.0:
                odds = ((a_yes + 0.5) * (h_no + 0.5)) / ((a_no + 0.5) * (h_yes + 0.5))
        else:
            odds, pval = 1.0, 1.0

        raw_pvals.append(float(pval))
        rows.append(
            {
                "id": ind,
                "name": INDICATOR_NAMES.get(ind, ind),
                "agent_count": a_yes,
                "human_count": h_yes,
                "agent_pct": round(100.0 * a_yes / max(n_pairs, 1), 2),
                "human_pct": round(100.0 * h_yes / max(n_pairs, 1), 2),
                "odds_ratio": round(float(odds), 3),
                "p_raw": float(pval),
                "cliffs_delta": round(cliffs_delta_binary(a_vec, h_vec), 4),
            }
        )

    adj_pvals = benjamini_hochberg(raw_pvals)
    for row, padj in zip(rows, adj_pvals):
        row["p_adj"] = round(float(padj), 4)

    overall_a = round(100.0 * float(ma["has_any_frozen"].mean()), 2) if n_pairs else 0.0
    overall_h = round(100.0 * float(mh["has_any_frozen"].mean()), 2) if n_pairs else 0.0

    return CEMResult(
        mode=mode,
        n_agent_eligible=len(a_pool),
        n_human_eligible=len(h_pool),
        n_matched_pairs=n_pairs,
        n_matched_strata=matched_strata,
        discarded_agent_pct=round(discarded_pct, 1),
        l1_before=round(l1_before, 4),
        l1_after=round(l1_after, 4),
        overall_agent_risky_pct=overall_a,
        overall_human_risky_pct=overall_h,
        indicator_rows=rows,
        matched_agent_ids=[int(x) for x in ma["pr_id"].tolist()],
        matched_human_ids=[int(x) for x in mh["pr_id"].tolist()],
    )

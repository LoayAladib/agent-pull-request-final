"""Pilot gate evaluation on 5,000 random agent PRs (candidate vs. frozen rates)."""

from __future__ import annotations

import pandas as pd

from risk_escape.config import CANDIDATE_PILOT_INDICATORS, FROZEN_INDICATORS, INDICATOR_NAMES
from risk_escape.detectors.base import Detection


def summarize_pilot(
    sampled_pr_ids: list[int],
    pr_ids_with_patch: list[int],
    detections: list[Detection],
) -> dict:
    """
    Compute pilot firing rates for both the candidate pool and the 10-indicator frozen catalog.

    Explicitly separates pre-cut candidate rate (incl. P2/D4/D6) from frozen 10-indicator rate
    so there is zero ambiguity between candidate and frozen totals.
    """
    n_sampled = len(sampled_pr_ids)
    n_with_patch = len(pr_ids_with_patch)
    patch_set = set(pr_ids_with_patch)
    hits_in_pilot = [d for d in detections if d.pr_id in patch_set]

    by_ind_prs: dict[str, set[int]] = {ind: set() for ind in CANDIDATE_PILOT_INDICATORS}
    by_ind_inst: dict[str, int] = {ind: 0 for ind in CANDIDATE_PILOT_INDICATORS}

    for d in hits_in_pilot:
        if d.indicator_id in by_ind_prs:
            by_ind_prs[d.indicator_id].add(d.pr_id)
            by_ind_inst[d.indicator_id] += 1

    rows = []
    for ind in CANDIDATE_PILOT_INDICATORS:
        pr_cnt = len(by_ind_prs[ind])
        inst_cnt = by_ind_inst[ind]
        rows.append(
            {
                "id": ind,
                "name": INDICATOR_NAMES.get(ind, ind),
                "prs": pr_cnt,
                "instances": inst_cnt,
                "pr_pct": round(100.0 * pr_cnt / max(n_with_patch, 1), 2),
                "retained_in_frozen": ind in FROZEN_INDICATORS,
            }
        )

    any_candidate_prs = len({d.pr_id for d in hits_in_pilot if d.indicator_id in CANDIDATE_PILOT_INDICATORS})
    any_frozen_prs = len({d.pr_id for d in hits_in_pilot if d.indicator_id in FROZEN_INDICATORS})
    any_with_p2_only_cut = len(
        {d.pr_id for d in hits_in_pilot if d.indicator_id in set(FROZEN_INDICATORS) | {"P2"}}
    )

    return {
        "n_sampled": n_sampled,
        "n_with_patch": n_with_patch,
        "rows": rows,
        "any_candidate_prs": any_candidate_prs,
        "any_candidate_pct": round(100.0 * any_candidate_prs / max(n_with_patch, 1), 2),
        "any_frozen_plus_p2_prs": any_with_p2_only_cut,
        "any_frozen_plus_p2_pct": round(100.0 * any_with_p2_only_cut / max(n_with_patch, 1), 2),
        "any_frozen_prs": any_frozen_prs,
        "any_frozen_pct": round(100.0 * any_frozen_prs / max(n_with_patch, 1), 2),
    }


def select_pilot_sample(prs_df: pd.DataFrame, sample_size: int = 5000, seed: int = 42) -> list[int]:
    """Deterministic random sample of agent PR IDs from curated subset."""
    n = min(sample_size, len(prs_df))
    sampled = prs_df.sample(n=n, random_state=seed)
    return [int(x) for x in sampled["id"].tolist()]

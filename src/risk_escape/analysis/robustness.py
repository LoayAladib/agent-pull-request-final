"""Offline robustness analyses that answer methodological concerns about the main results.

Everything here runs from the persisted PR-level frames (``frames/frames.pkl`` written by the
full pipeline), so it never repeats the multi-hour scan. Outputs go to ``robustness.json``.

Analyses
--------
* ``escape_size_adjusted``: agent versus human escape, adjusted for patch size and manifest/CI touch.
* ``cluster_bootstrap``: repository-clustered bootstrap intervals for the headline escape rates.
* ``size_bands``: escape against its chance expectation by patch-size band (patch size mechanically
  raises escape, so the excess over chance is the informative quantity).
* ``chance_restricted``: the chance baseline repeated with lockfiles, generated and vendored files
  removed from the set of commentable lines.
* ``outdated_comments``: share of comments made on an earlier commit than the one they attach to,
  escape from comments that never moved, and a file-level rule that ignores line numbers.
* ``matched_pairs``: McNemar / conditional odds ratios for the 1:1 exact matched pairs.
* ``within_repo_checks``: Mantel-Haenszel odds ratios stratified by repository, with a repository
  cluster bootstrap, and concentration of events (a check on the very narrow D7 interval).
* ``review_funnel``: risky merged PRs, any human review event, inline comment, localised comment.
* ``alert_burden``: what "risk highlighting" would show per PR if the detectors were replayed.
* ``bot_coverage``: share of risky agent PRs where a bot comment localises on a risky hunk.
* ``persistence_by_indicator``: Kaplan-Meier survival by indicator and at PR level.
* ``time_ordering``: escape when the order of comments and risky hunks in the PR's commit list is
  respected, hunks removed again before merge are dropped, and merge commits are set aside.
* ``persistence_hazard``, ``persistence_removal_modes``, ``persistence_exclusion``: a grouped-time
  hazard model for removal, how removed instances disappeared, and bounds for untraced PRs.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from risk_escape.analysis.chance import merge_intervals, overlap_length
from risk_escape.analysis.escape import build_comment_anchors, compute_escape_metrics
from risk_escape.analysis.ordering import analyse_time_ordering
from risk_escape.analysis.persistence import km_survival_at
from risk_escape.analysis.persistence_models import exclusion_bounds, hazard_model, removal_modes, repo_activity
from risk_escape.config import CACHE_DIR, DATA_DIR, FROZEN_INDICATORS, INDICATOR_CATEGORY, LOCKFILE_FILENAMES, RAW_RESULTS_DIR
from risk_escape.data.aidev import is_bot_login
from risk_escape.detectors.base import VENDOR_PATH_RE, normalize_path
from risk_escape.matching.cem import benjamini_hochberg, run_cem_matching

SIZE_BANDS = (("1-10", 0, 10), ("11-50", 11, 50), ("51-200", 51, 200), ("201-1000", 201, 1000), (">1000", 1001, 10**9))
GENERATED_SUFFIXES = (".min.js", ".min.css", ".map", ".snap", ".svg", ".lock", ".sum", ".pb.go", "_pb2.py")
N_BOOT = 2000
SEED = 20261201


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


def not_generated_path(path: str) -> bool:
    """True for files a reviewer can plausibly comment on (not lockfiles, generated or vendored)."""
    p = normalize_path(path)
    name = p.rsplit("/", 1)[-1]
    if name in LOCKFILE_FILENAMES or name.endswith(GENERATED_SUFFIXES) or VENDOR_PATH_RE.search(p):
        return False
    return "generated" not in p.lower()


def _by_pr(dets: list) -> dict[int, list]:
    out: dict[int, list] = {}
    for d in dets:
        out.setdefault(int(d.pr_id), []).append(d)
    return out


def _human_anchors(frames: Mapping[str, Any]) -> dict[int, list]:
    """Rebuild the human-arm comment anchors exactly as the pipeline does (non-author, non-bot)."""
    hc_cov = frames["human_cov"]
    hc = frames["human_comments"].copy()
    url_to_id = {str(r.html_url): int(r.pr_id) for r in hc_cov.itertuples(index=False)}
    url_to_author = {str(r.html_url): str(r.author or "") for r in hc_cov.itertuples(index=False)}
    hc["pr_id"] = hc["html_url"].map(url_to_id)
    hc = hc[hc["pr_id"].notna() & hc["path"].notna() & hc["diff_hunk"].notna()].copy()
    hc = hc[~hc.apply(lambda row: is_bot_login(row["author"], row["author_type"]), axis=1)]
    hc = hc[hc["author"].fillna("") != hc["html_url"].map(url_to_author).fillna("")]
    hc = hc.rename(columns={"author": "user"})
    return build_comment_anchors(hc, pr_id_col="pr_id")


def _risky_reviewed(ids: list[int], dets_by_pr: Mapping[int, list]) -> list[int]:
    return [p for p in sorted(ids) if any(d.indicator_id in FROZEN_INDICATORS for d in dets_by_pr.get(p, []))]


def chance_table(
    risky_ids: list[int],
    dets_by_pr: Mapping[int, list],
    anchors_by_pr: Mapping[int, list],
    hunks_by_pr: Mapping[int, Mapping[str, list]],
    delta: int = 3,
    path_ok=None,
) -> pd.DataFrame:
    """Per-PR observed escape (anchor rule) and chance-expected escape probability.

    Mirrors ``chance_localization``; ``path_ok`` optionally removes files from the commentable lines.
    """
    rows = []
    for pid in sorted({int(p) for p in risky_ids}):
        dets = [d for d in dets_by_pr.get(pid, []) if d.indicator_id in FROZEN_INDICATORS]
        anchors = anchors_by_pr.get(pid, [])
        if not dets or not anchors:
            continue
        commentable = {
            normalize_path(f): merge_intervals(iv)
            for f, iv in (hunks_by_pr.get(pid) or {}).items()
            if path_ok is None or path_ok(f)
        }
        total = sum(b - a + 1 for ivs in commentable.values() for a, b in ivs)
        if total <= 0:
            continue
        locations = {(normalize_path(c.file_path), int(c.anchor_line)) for c in anchors}
        k = len(locations)
        windows: dict[str, list] = {}
        for d in dets:
            windows.setdefault(normalize_path(d.file_path), []).append((d.hunk_start - delta, d.hunk_end + delta))
        windows = {f: merge_intervals(iv) for f, iv in windows.items()}
        covered = sum(overlap_length(iv, commentable.get(f, [])) for f, iv in windows.items())
        q = min(1.0, covered / total)
        localised = any(any(a <= line <= b for a, b in windows.get(f, [])) for f, line in locations)
        rows.append({"pr_id": pid, "obs_escape": 0 if localised else 1, "exp_escape": (1.0 - q) ** k, "k": k, "lines": total})
    return pd.DataFrame(rows)


def _band(loc: int) -> str:
    for name, lo, hi in SIZE_BANDS:
        if lo <= loc <= hi:
            return name
    return SIZE_BANDS[-1][0]


def _cluster_boot_mean(values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> list[float]:
    """Percentile CI (in percent) for a mean, resampling clusters."""
    codes, uniq = pd.factorize(clusters)
    sums = np.bincount(codes, weights=values, minlength=len(uniq))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    est = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(uniq), len(uniq))
        est.append(100.0 * sums[idx].sum() / cnt[idx].sum())
    return [_r(np.percentile(est, 2.5), 1), _r(np.percentile(est, 97.5), 1)]


def _logit_cluster(df: pd.DataFrame, formula_cols: list[str], term: str) -> dict:
    x = sm.add_constant(df[formula_cols].astype(float))
    res = sm.GLM(df["escape"].astype(float), x, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["repo"])[0]}
    )
    ci = res.conf_int().loc[term]
    return {
        "or": _r(np.exp(res.params[term]), 3),
        "ci": [_r(np.exp(ci[0]), 3), _r(np.exp(ci[1]), 3)],
        "p": float(res.pvalues[term]),
    }


def escape_arms(frames: Mapping[str, Any]) -> tuple[pd.DataFrame, dict]:
    """PR-level escape table for both arms (hunk rule, delta = 3) and the rebuilt metrics."""
    a_cov, h_cov = frames["agent_cov"], frames["human_cov"]
    a_dets, h_dets = _by_pr(frames["agent_dets"]), _by_pr(frames["human_dets"])
    a_anchors = build_comment_anchors(frames["agent_comments"], pr_id_col="pr_id")
    h_anchors = _human_anchors(frames)
    a_loc = {int(r.pr_id): int(r.changed_loc) for r in a_cov.itertuples(index=False)}
    h_loc = {int(r.pr_id): int(r.changed_loc) for r in h_cov.itertuples(index=False)}
    a_ids = _risky_reviewed(list(a_anchors), a_dets)
    h_ids = _risky_reviewed(list(h_anchors), h_dets)
    a_m = compute_escape_metrics(a_ids, a_dets, a_anchors, a_loc, delta=3, mode="hunk")
    h_m = compute_escape_metrics(h_ids, h_dets, h_anchors, h_loc, delta=3, mode="hunk")
    a_info = a_cov.set_index("pr_id")
    h_info = h_cov.set_index("pr_id")
    rows = []
    for arm, m, info in (("agent", a_m, a_info), ("human", h_m, h_info)):
        for pid, esc in m["pr_escape_map"].items():
            r = info.loc[pid]
            rows.append(
                {
                    "pr_id": int(pid),
                    "arm": arm,
                    "is_agent": int(arm == "agent"),
                    "repo": str(r["repo"]),
                    "escape": int(esc),
                    "changed_loc": int(r["changed_loc"]),
                    "log_loc": float(np.log1p(r["changed_loc"])),
                    "touches_manifest_or_ci": float(r["touches_manifest_or_ci"]),
                }
            )
    ctx = {
        "agent_anchors": a_anchors,
        "human_anchors": h_anchors,
        "agent_dets": a_dets,
        "human_dets": h_dets,
        "agent_ids": a_ids,
        "human_ids": h_ids,
        "agent_metrics": a_m,
        "human_metrics": h_m,
    }
    return pd.DataFrame(rows), ctx


def analyse_escape(frames: Mapping[str, Any], esc: pd.DataFrame, ctx: Mapping[str, Any]) -> dict:
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {}
    a, h = esc[esc.arm == "agent"], esc[esc.arm == "human"]
    out["rebuilt"] = {
        "agent_n": int(len(a)),
        "agent_rer_pct": _r(100 * a.escape.mean(), 2),
        "human_n": int(len(h)),
        "human_rer_pct": _r(100 * h.escape.mean(), 2),
    }

    # Agent versus human escape, adjusted for size and manifest/CI touch.
    diff_pp = 100 * (a.escape.mean() - h.escape.mean())
    unadj = _logit_cluster(esc, ["is_agent"], "is_agent")
    adj = _logit_cluster(esc, ["is_agent", "log_loc", "touches_manifest_or_ci"], "is_agent")
    out["escape_size_adjusted"] = {
        "difference_pp": _r(diff_pp, 1),
        "unadjusted": unadj,
        "adjusted": adj,
        "median_loc": {"agent": int(a.changed_loc.median()), "human": int(h.changed_loc.median())},
    }

    # Repository-cluster bootstrap intervals for the headline rates.
    out["cluster_bootstrap"] = {
        "agent_ci": _cluster_boot_mean(a.escape.to_numpy(float), a.repo.to_numpy(), rng),
        "human_ci": _cluster_boot_mean(h.escape.to_numpy(float), h.repo.to_numpy(), rng),
        "agent_repos": int(a.repo.nunique()),
        "human_repos": int(h.repo.nunique()),
        "share_copilot_reviewed": None,
    }
    a_cov = frames["agent_cov"].set_index("pr_id")
    agent_label = a.pr_id.map(a_cov["agent"])
    copilot = float((agent_label == "Copilot").mean())
    out["cluster_bootstrap"]["share_copilot_reviewed"] = _r(100 * copilot, 1)
    per_agent = {}
    for name, sub in a.groupby(agent_label):
        per_agent[str(name)] = {
            "n": int(len(sub)),
            "rer_pct": _r(100 * sub.escape.mean(), 1),
            "ci": _cluster_boot_mean(sub.escape.to_numpy(float), sub.repo.to_numpy(), rng),
        }
    out["cluster_bootstrap"]["per_agent"] = per_agent
    nc = a[agent_label != "Copilot"]
    out["cluster_bootstrap"]["agent_excl_copilot"] = {
        "n": int(len(nc)),
        "rer_pct": _r(100 * nc.escape.mean(), 1),
        "ci": _cluster_boot_mean(nc.escape.to_numpy(float), nc.repo.to_numpy(), rng),
    }

    # Chance expectation by size band, and with a restricted set of commentable files.
    def chance_for(arm: str, path_ok=None) -> pd.DataFrame:
        hunks = frames["agent_hunks"] if arm == "agent" else frames["human_hunks"]
        ids = ctx["agent_ids"] if arm == "agent" else ctx["human_ids"]
        dets = ctx["agent_dets"] if arm == "agent" else ctx["human_dets"]
        anchors = ctx["agent_anchors"] if arm == "agent" else ctx["human_anchors"]
        return chance_table(ids, dets, anchors, hunks, delta=3, path_ok=path_ok)

    loc_by_pr = esc.set_index("pr_id")["changed_loc"]
    repo_by_pr = esc.set_index("pr_id")["repo"]
    for key, path_ok in (("size_bands", None), ("chance_restricted", not_generated_path)):
        block: dict[str, Any] = {}
        for arm in ("agent", "human"):
            tab = chance_for(arm, path_ok)
            tab["band"] = tab.pr_id.map(loc_by_pr).map(_band)
            tab["repo"] = tab.pr_id.map(repo_by_pr)
            overall = {
                "n": int(len(tab)),
                "observed_pct": _r(100 * tab.obs_escape.mean(), 1),
                "chance_pct": _r(100 * tab.exp_escape.mean(), 1),
            }
            overall["difference_pp"] = _r(overall["observed_pct"] - overall["chance_pct"], 1)
            # Repository-cluster bootstrap for the difference observed minus chance.
            codes, uniq = pd.factorize(tab.repo)
            d = (tab.obs_escape - tab.exp_escape).to_numpy(float)
            sums = np.bincount(codes, weights=d, minlength=len(uniq))
            cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
            est = [100 * sums[i].sum() / cnt[i].sum() for i in (rng.integers(0, len(uniq), len(uniq)) for _ in range(N_BOOT))]
            overall["difference_ci"] = [_r(np.percentile(est, 2.5), 1), _r(np.percentile(est, 97.5), 1)]
            block[arm] = {"overall": overall}
            if key == "size_bands":
                bands = {}
                for name, _, _ in SIZE_BANDS:
                    sub = tab[tab.band == name]
                    if len(sub):
                        bands[name] = {
                            "n": int(len(sub)),
                            "observed_pct": _r(100 * sub.obs_escape.mean(), 1),
                            "chance_pct": _r(100 * sub.exp_escape.mean(), 1),
                            "difference_pp": _r(100 * (sub.obs_escape.mean() - sub.exp_escape.mean()), 1),
                        }
                block[arm]["bands"] = bands
        out[key] = block
    return out


def analyse_outdated(frames: Mapping[str, Any], ctx: Mapping[str, Any]) -> dict:
    """Do comment coordinates line up with the final diff?

    GitHub gives each inline comment the commit it was made on (``original_commit_id``) and the
    commit it now attaches to (``commit_id``). When they differ, the comment was made on an earlier
    commit and its line numbers may not match the merged diff. ``position`` is never null in AIDev,
    so it cannot flag outdated comments. We report (i) how many comments were made on an earlier
    commit, (ii) escape using only comments that did not move, and (iii) a file-level rule that
    credits any comment on a file with a risky hunk, which does not depend on line numbers.
    """
    rc = frames["agent_comments"]
    risky = set(ctx["agent_ids"])
    on_risky = rc[rc["pr_id"].isin(risky)]
    moved = on_risky["commit_id"] != on_risky["original_commit_id"]
    per_pr_any = on_risky.assign(m=moved).groupby("pr_id")["m"].any()
    unmoved = rc[rc["commit_id"] == rc["original_commit_id"]]
    loc = {int(r.pr_id): int(r.changed_loc) for r in frames["agent_cov"].itertuples(index=False)}
    h_loc = {int(r.pr_id): int(r.changed_loc) for r in frames["human_cov"].itertuples(index=False)}
    dets = ctx["agent_dets"]

    anchors_u = build_comment_anchors(unmoved, pr_id_col="pr_id")
    m_u = compute_escape_metrics(_risky_reviewed(list(anchors_u), dets), dets, anchors_u, loc, delta=3, mode="hunk")
    m_file_a = compute_escape_metrics(ctx["agent_ids"], dets, ctx["agent_anchors"], loc, delta=10**7, mode="hunk")
    m_file_h = compute_escape_metrics(ctx["human_ids"], ctx["human_dets"], ctx["human_anchors"], h_loc, delta=10**7, mode="hunk")
    return {
        "comments_on_risky_prs": int(len(on_risky)),
        "made_on_earlier_commit": int(moved.sum()),
        "made_on_earlier_commit_pct": _r(100 * moved.mean(), 1),
        "risky_prs_with_any_earlier_commit_comment_pct": _r(100 * per_pr_any.mean(), 1),
        "position_null_comments": int(rc["position"].isna().sum()),
        "unmoved_comments_only": {
            "n_risky_reviewed": int(m_u["n_risky_prs"]),
            "n_escaped": int(m_u["n_escaped_prs"]),
            "rer_pct": m_u["rer_pct"],
            "rer_ci": m_u["rer_ci"],
        },
        "file_level_rule": {
            "agent": {"n": int(m_file_a["n_risky_prs"]), "n_escaped": int(m_file_a["n_escaped_prs"]), "rer_pct": m_file_a["rer_pct"], "rer_ci": m_file_a["rer_ci"]},
            "human": {"n": int(m_file_h["n_risky_prs"]), "n_escaped": int(m_file_h["n_escaped_prs"]), "rer_pct": m_file_h["rer_pct"], "rer_ci": m_file_h["rer_ci"]},
        },
        "human_arm": "commit fields are not stored for the harvested human comments, so only the file-level rule applies",
    }


def _clopper_pearson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def analyse_pairs(frames: Mapping[str, Any]) -> dict:
    """McNemar and conditional odds ratios for the exactly matched agent-human pairs."""
    a_cov = frames["agent_cov"]
    h_cov = frames["human_cov"]
    a_merged = a_cov[a_cov["is_merged"]].copy()
    res = run_cem_matching(a_merged, h_cov, mode="exact", seed=42)
    a = a_merged.set_index("pr_id").loc[res.matched_agent_ids]
    h = h_cov.set_index("pr_id").loc[res.matched_human_ids]
    rows = []
    cols = [("any", "has_any_frozen"), *[(i, f"has_{i}") for i in FROZEN_INDICATORS]]
    for label, col in cols:
        x, y = a[col].to_numpy(int), h[col].to_numpy(int)
        b = int(((x == 1) & (y == 0)).sum())
        c = int(((x == 0) & (y == 1)).sum())
        p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        lo, hi = _clopper_pearson(b, b + c)
        or_cond = (b / c) if c else float("inf")
        rows.append(
            {
                "id": label,
                "agent_only": b,
                "human_only": c,
                "both": int(((x == 1) & (y == 1)).sum()),
                "neither": int(((x == 0) & (y == 0)).sum()),
                "conditional_or": _r(or_cond, 2) if np.isfinite(or_cond) else None,
                "or_ci": [_r(lo / (1 - lo), 2) if lo < 1 else None, _r(hi / (1 - hi), 2) if hi < 1 else None],
                "p": p,
            }
        )
    adj = benjamini_hochberg([r["p"] for r in rows[1:]])
    for r, pa in zip(rows[1:], adj):
        r["p_adj"] = float(pa)
    return {"n_pairs": int(res.n_matched_pairs), "rows": rows}


def _mh(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = df.groupby("repo")
    a1 = g.apply(lambda s: int(((s.is_agent == 1) & (s[col] == 1)).sum())).to_numpy(float)
    a0 = g.apply(lambda s: int(((s.is_agent == 1) & (s[col] == 0)).sum())).to_numpy(float)
    h1 = g.apply(lambda s: int(((s.is_agent == 0) & (s[col] == 1)).sum())).to_numpy(float)
    h0 = g.apply(lambda s: int(((s.is_agent == 0) & (s[col] == 0)).sum())).to_numpy(float)
    n = a1 + a0 + h1 + h0
    return a1 * h0 / n, a0 * h1 / n, np.array(g.size())


def analyse_within_repo(frames: Mapping[str, Any]) -> dict:
    """Repository-stratified Mantel-Haenszel odds ratios with a repository cluster bootstrap."""
    a_cov = frames["agent_cov"]
    a = a_cov[a_cov["is_merged"]].copy()
    h = frames["human_cov"].copy()
    shared = set(a["repo"]) & set(h["repo"])
    a = a[a["repo"].isin(shared)].assign(is_agent=1)
    h = h[h["repo"].isin(shared)].assign(is_agent=0)
    cols = ["repo", "is_agent", "has_any_frozen", *[f"has_{i}" for i in FROZEN_INDICATORS]]
    df = pd.concat([a[cols], h[cols]], ignore_index=True)
    rng = np.random.default_rng(SEED)
    out = {}
    for label, col in (("any", "has_any_frozen"), ("D7", "has_D7"), ("W1", "has_W1"), ("W3", "has_W3")):
        num, den, _ = _mh(df, col)
        point = num.sum() / den.sum() if den.sum() else float("nan")
        boots = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(num), len(num))
            d = den[idx].sum()
            if d > 0:
                boots.append(num[idx].sum() / d)
        ev = df[df[col] == 1].groupby("repo").size().sort_values(ascending=False)
        ev_arm = df[df[col] == 1].groupby("is_agent").size()
        out[label] = {
            "mh_or": _r(point, 2),
            "mh_ci": [_r(np.percentile(boots, 2.5), 2), _r(np.percentile(boots, 97.5), 2)],
            "events": int(ev.sum()),
            "events_agent": int(ev_arm.get(1, 0)),
            "events_human": int(ev_arm.get(0, 0)),
            "repos_with_events": int(len(ev)),
            "top3_repo_share_pct": _r(100 * ev.head(3).sum() / max(ev.sum(), 1), 1),
            "top1_repo_share_pct": _r(100 * ev.head(1).sum() / max(ev.sum(), 1), 1),
        }
    return out


def _review_events(reviews: pd.DataFrame, pr_author: Mapping[int, str]) -> pd.DataFrame:
    rv = reviews.copy()
    rv = rv[~rv["user"].map(lambda u: is_bot_login(u, "User"))]
    rv = rv[rv["user"].fillna("") != rv["pr_id"].map(pr_author).fillna("")]
    return rv


def analyse_funnel(frames: Mapping[str, Any], esc: pd.DataFrame, prs: pd.DataFrame) -> dict:
    """Risky merged PRs, then any human review event, inline comment, localised comment."""
    a_cov = frames["agent_cov"]
    risky_a = a_cov[a_cov["is_merged"] & (a_cov["has_any_frozen"] == 1)]
    pr_author = {int(r.id): str(r.user or "") for r in prs.itertuples(index=False)}
    rv = _review_events(frames["reviews"], pr_author)
    any_ev = set(rv["pr_id"].astype(int))
    approved = set(rv.loc[rv["state"].astype(str).str.upper() == "APPROVED", "pr_id"].astype(int))
    inline = set(esc.loc[esc.arm == "agent", "pr_id"])
    localised = set(esc.loc[(esc.arm == "agent") & (esc.escape == 0), "pr_id"])
    risky_ids = set(risky_a["pr_id"].astype(int))
    inline_any_event = inline | (risky_ids & any_ev)
    agent = {
        "risky_merged": len(risky_ids),
        "any_human_review_event": len(risky_ids & (any_ev | inline)),
        "approved": len(risky_ids & approved),
        "inline_comment": len(risky_ids & inline),
        "localised_comment": len(risky_ids & localised),
        "review_event_without_inline": len((risky_ids & (any_ev | inline)) - inline),
    }
    del inline_any_event

    h_cov = frames["human_cov"]
    risky_h = h_cov[h_cov["has_any_frozen"] == 1]
    # Review events for the human arm are stored with the harvested PRs (first 20 reviews per PR).
    human_reviews = pd.read_parquet(DATA_DIR / "human_prs.parquet", columns=["pr_id", "reviews_json"])
    reviews_json = dict(zip(human_reviews["pr_id"].astype(int), human_reviews["reviews_json"]))
    human_any: set[int] = set()
    human_appr: set[int] = set()
    for r in risky_h.itertuples(index=False):
        raw = reviews_json.get(int(r.pr_id))
        try:
            nodes = json.loads(raw) if isinstance(raw, str) else []
        except json.JSONDecodeError:
            nodes = []
        author = str(r.author or "")
        ok = [
            n
            for n in nodes
            if isinstance(n, dict)
            and str((n.get("author") or {}).get("login") or "") not in ("", author)
            and (n.get("author") or {}).get("__typename") != "Bot"
            and not is_bot_login(str((n.get("author") or {}).get("login") or ""), "User")
        ]
        if ok:
            human_any.add(int(r.pr_id))
        if any(str(n.get("state", "")).upper() == "APPROVED" for n in ok):
            human_appr.add(int(r.pr_id))
    h_ids = set(risky_h["pr_id"].astype(int))
    h_inline = set(esc.loc[esc.arm == "human", "pr_id"])
    h_loc = set(esc.loc[(esc.arm == "human") & (esc.escape == 0), "pr_id"])
    human = {
        "risky_merged": len(h_ids),
        "any_human_review_event": len(h_ids & (human_any | h_inline)),
        "review_event_without_inline": len((h_ids & human_any) - h_inline),
        "approved": len(h_ids & human_appr),
        "inline_comment": len(h_ids & h_inline),
        "localised_comment": len(h_ids & h_loc),
    }
    return {"agent": agent, "human": human}


def analyse_alert_burden(frames: Mapping[str, Any], esc: pd.DataFrame) -> dict:
    """Replay the frozen detectors as risk highlighting on merged agent PRs."""
    a_cov = frames["agent_cov"]
    merged = a_cov[a_cov["is_merged"]]
    dets = [d for d in frames["agent_dets"] if d.indicator_id in FROZEN_INDICATORS]
    merged_ids = set(merged["pr_id"].astype(int))
    hunks: dict[int, set] = {}
    for d in dets:
        if int(d.pr_id) in merged_ids:
            hunks.setdefault(int(d.pr_id), set()).add((normalize_path(d.file_path), d.hunk_start, d.hunk_end))
    counts = np.array([len(v) for v in hunks.values()])
    reviewed = set(esc.loc[esc.arm == "agent", "pr_id"])
    return {
        "merged_prs": int(len(merged_ids)),
        "flagged_prs": int(len(hunks)),
        "flagged_pct": _r(100 * len(hunks) / max(len(merged_ids), 1), 1),
        "highlights_per_flagged_pr": {
            "median": float(np.median(counts)),
            "p90": float(np.percentile(counts, 90)),
            "mean": _r(counts.mean(), 1),
        },
        "highlights_per_100_merged_prs": _r(100 * counts.sum() / max(len(merged_ids), 1), 1),
        "flagged_prs_with_five_or_fewer_pct": _r(100 * (counts <= 5).mean(), 1),
        "reviewed_flagged_prs": int(len(reviewed)),
    }


def analyse_bots(frames: Mapping[str, Any], ctx: Mapping[str, Any], prs: pd.DataFrame, raw_comments: pd.DataFrame) -> dict:
    """Do bot comments (Dependabot, CodeQL and similar) localise on the risky hunks of agent PRs?"""
    a_cov = frames["agent_cov"]
    risky = a_cov[a_cov["is_merged"] & (a_cov["has_any_frozen"] == 1)]
    risky_ids = set(risky["pr_id"].astype(int))
    rc = raw_comments[raw_comments["path"].notna() & raw_comments["diff_hunk"].notna()].copy()
    is_bot = rc["user_type"].astype(str).ne("User") | rc["user"].map(lambda u: is_bot_login(u, "User"))
    bots = rc[is_bot]
    joined = bots.merge(prs[["id", "html_url"]], left_on="pr_key", right_on="html_url", how="inner")
    joined = joined.rename(columns={"id_y": "pr_id"}) if "id_y" in joined.columns else joined.rename(columns={"id": "pr_id"})
    joined = joined[joined["pr_id"].isin(risky_ids)]
    joined["user"] = joined["user"].fillna("")
    anchors = build_comment_anchors(joined, pr_id_col="pr_id")
    dets = ctx["agent_dets"]
    from risk_escape.analysis.escape import comment_attends_detection

    localised = set()
    for pid, comments in anchors.items():
        ds = [d for d in dets.get(pid, []) if d.indicator_id in FROZEN_INDICATORS]
        if any(comment_attends_detection(c, d, 3, "hunk") for c in comments for d in ds):
            localised.add(pid)
    human_localised = set(ctx["agent_metrics"]["pr_escape_map"]) - {p for p, e in ctx["agent_metrics"]["pr_escape_map"].items() if e}
    top = joined["user"].value_counts().head(5).to_dict()
    return {
        "risky_merged_prs": int(len(risky_ids)),
        "with_bot_inline_comment": int(len(anchors)),
        "with_bot_comment_on_risky_hunk": int(len(localised)),
        "with_human_comment_on_risky_hunk": int(len(human_localised & risky_ids)),
        "with_bot_or_human_on_risky_hunk": int(len((localised | human_localised) & risky_ids)),
        "top_bot_accounts": {str(k): int(v) for k, v in top.items()},
    }


AGENT_MENTION_RE = re.compile(r"@(?:copilot|codex|devin(?:-ai)?|claude|cursor(?:ai)?|jules|google-labs-jules|openai-codex)\b", re.IGNORECASE)
AGENT_MARKER_RE = re.compile(
    r"generated with \[?claude code|co-authored-by:\s*claude|claude\.ai/code|\bcodex\b.{0,20}(?:generated|agent)|"
    r"cursor agent|cursoragent|devin\.ai|created by devin|google[- ]jules|\bjules\b.{0,20}agent|copilot (?:coding )?agent|"
    r"\U0001f916 generated|generated by (?:an )?ai|written by (?:an )?ai",
    re.IGNORECASE,
)


def analyse_provenance(frames: Mapping[str, Any], ctx: Mapping[str, Any], prs: pd.DataFrame, raw_comments: pd.DataFrame) -> dict:
    """Who is the author and who is the reviewer? Self-review, agent-directed comments, and
    agent-assisted PRs hidden in the human arm."""
    out: dict[str, Any] = {}

    # (a) Inline comments written by the PR author are removed by the non-author rule.
    pr_user = prs.set_index("id")["user"]
    pr_agent = prs.set_index("id")["agent"] if "agent" in prs.columns else None
    rc = raw_comments[raw_comments["path"].notna() & raw_comments["diff_hunk"].notna() & raw_comments["user_type"].astype(str).eq("User")]
    j = rc.merge(prs[["id", "html_url"]], left_on="pr_key", right_on="html_url", how="inner")
    pid_col = "id_y" if "id_y" in j.columns else "id"
    j["pr_id"] = j[pid_col]
    j["self"] = j["user"].fillna("") == j["pr_id"].map(pr_user).fillna("")
    if pr_agent is not None:
        j["agent"] = j["pr_id"].map(pr_agent)
        per = {}
        for ag, sub in j.groupby("agent"):
            by_pr = sub.groupby("pr_id")["self"].agg(["all", "any"])
            per[str(ag)] = {
                "prs_with_inline_comments": int(len(by_pr)),
                "prs_only_self_comments": int(by_pr["all"].sum()),
                "self_comment_pct": _r(100 * sub["self"].mean(), 1),
            }
        out["self_review_by_agent"] = per

    # (a2) Operator-inclusive rule: where the PR is opened under the human operator's own account
    # (Codex, Cursor, Claude Code), that person is the likely reviewer, so count their comments too.
    operated = {"OpenAI_Codex", "Cursor", "Claude_Code"}
    cov = frames["agent_cov"]
    merged_ids = set(cov.loc[cov["is_merged"], "pr_id"].astype(int))
    cols = ["pr_id", "user", "path", "diff_hunk"]
    self_rows = j[j["self"] & j["agent"].isin(operated) & j["pr_id"].isin(merged_ids)][cols]
    base = frames["agent_comments"][cols]
    combined = pd.concat([base, self_rows], ignore_index=True)
    anchors_op = build_comment_anchors(combined, pr_id_col="pr_id")
    loc_all = {int(r.pr_id): int(r.changed_loc) for r in cov.itertuples(index=False)}
    ids_op = _risky_reviewed(list(anchors_op), ctx["agent_dets"])
    m_op = compute_escape_metrics(ids_op, ctx["agent_dets"], anchors_op, loc_all, delta=3, mode="hunk")
    agent_of = cov.set_index("pr_id")["agent"]
    per_op = {}
    for name in sorted(operated):
        sel = [pid for pid, e in m_op["pr_escape_map"].items() if agent_of.get(pid) == name]
        if sel:
            per_op[name] = {"n": len(sel), "rer_pct": _r(100 * np.mean([m_op["pr_escape_map"][p] for p in sel]), 1)}
    out["operator_inclusive"] = {
        "n_risky_reviewed": int(m_op["n_risky_prs"]),
        "n_escaped": int(m_op["n_escaped_prs"]),
        "rer_pct": m_op["rer_pct"],
        "rer_ci": m_op["rer_ci"],
        "operated_agents": per_op,
    }

    # (b) Non-author comments that address the agent (@copilot fix this) are instructions, not review.
    rcm = frames["agent_comments"]
    risky = set(ctx["agent_ids"])
    on = rcm[rcm["pr_id"].isin(risky)].copy()
    on["to_agent"] = on["body"].fillna("").map(lambda b: bool(AGENT_MENTION_RE.search(b)))
    kept = on[~on["to_agent"]]
    anchors = build_comment_anchors(kept, pr_id_col="pr_id")
    loc = {int(r.pr_id): int(r.changed_loc) for r in frames["agent_cov"].itertuples(index=False)}
    ids = _risky_reviewed(list(anchors), ctx["agent_dets"])
    m = compute_escape_metrics(ids, ctx["agent_dets"], anchors, loc, delta=3, mode="hunk")
    out["agent_directed_comments"] = {
        "comments_on_risky_prs": int(len(on)),
        "addressed_to_agent": int(on["to_agent"].sum()),
        "addressed_pct": _r(100 * on["to_agent"].mean(), 1),
        "excluding_them": {"n_risky_reviewed": int(m["n_risky_prs"]), "n_escaped": int(m["n_escaped_prs"]), "rer_pct": m["rer_pct"], "rer_ci": m["rer_ci"]},
    }

    # (c) Agent-assisted PRs among the "human" PRs, from visible markers in title and body.
    hp = pd.read_parquet(RAW_RESULTS_DIR.parent.parent / "data" / "human_prs.parquet", columns=["pr_id", "title", "body"])
    text = (hp["title"].fillna("") + "\n" + hp["body"].fillna("")).astype(str)
    flagged = set(hp.loc[text.map(lambda t: bool(AGENT_MARKER_RE.search(t))), "pr_id"].astype(int))
    h_cov = frames["human_cov"]
    kept_ids = [p for p in ctx["human_ids"] if int(p) not in flagged]
    h_loc = {int(r.pr_id): int(r.changed_loc) for r in h_cov.itertuples(index=False)}
    hm = compute_escape_metrics(kept_ids, ctx["human_dets"], ctx["human_anchors"], h_loc, delta=3, mode="hunk")
    out["human_arm_markers"] = {
        "human_prs": int(len(hp)),
        "with_agent_marker": int(len(flagged)),
        "with_agent_marker_pct": _r(100 * len(flagged) / max(len(hp), 1), 2),
        "risky_reviewed_with_marker": int(len([p for p in ctx["human_ids"] if int(p) in flagged])),
        "excluding_marked": {"n_risky_reviewed": int(hm["n_risky_prs"]), "rer_pct": hm["rer_pct"], "rer_ci": hm["rer_ci"]},
    }
    return out


QUALITATIVE_QUOTA = {"RC1": 30, "RC2": 10, "RC3": 30, "RC4": 30}


def write_qualitative_sheet(frames: Mapping[str, Any], esc: pd.DataFrame, ctx: Mapping[str, Any], prs: pd.DataFrame, out_csv: Path) -> dict:
    """Write a stratified random sample of escaped risky agent PRs for manual classification.

    The label columns are left empty on purpose: classifying each escape as an expected change,
    a plausible silent review, or a genuine miss is a human judgement that the authors must make.
    """
    if out_csv.exists():
        raise FileExistsError(f"Qualitative sample already exists; preserve or move it before generating a new sample: {out_csv}")
    rng = np.random.default_rng(SEED)
    escaped = esc[(esc.arm == "agent") & (esc.escape == 1)]["pr_id"].astype(int).tolist()
    url = prs.set_index("id")["html_url"]
    title = prs.set_index("id")["title"]
    agent = frames["agent_cov"].set_index("pr_id")["agent"]
    n_comments = {pid: len(v) for pid, v in ctx["agent_anchors"].items()}
    by_cat: dict[str, list[int]] = {c: [] for c in QUALITATIVE_QUOTA}
    for pid in escaped:
        cats = [INDICATOR_CATEGORY[d.indicator_id] for d in ctx["agent_dets"].get(pid, []) if d.indicator_id in FROZEN_INDICATORS]
        if cats:
            by_cat[max(set(cats), key=cats.count)].append(pid)
    rows = []
    for cat, quota in QUALITATIVE_QUOTA.items():
        pool = sorted(by_cat.get(cat, []))
        take = rng.choice(pool, size=min(quota, len(pool)), replace=False).tolist() if pool else []
        for pid in take:
            dets = [d for d in ctx["agent_dets"][pid] if d.indicator_id in FROZEN_INDICATORS]
            first = dets[0]
            rows.append(
                {
                    "pr_id": pid,
                    "stratum": cat,
                    "agent": str(agent.get(pid, "")),
                    "pr_url": str(url.get(pid, "")),
                    "pr_title": str(title.get(pid, ""))[:140],
                    "indicators": ";".join(sorted({d.indicator_id for d in dets})),
                    "example_file": first.file_path,
                    "example_lines": f"{first.hunk_start}-{first.hunk_end}",
                    "n_risk_instances": len(dets),
                    "n_inline_comments": n_comments.get(pid, 0),
                    "notes": "",
                    "coder_a_label": "",
                    "coder_b_label": "",
                    "adjudicated_label": "",
                }
            )
    sheet = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_csv, index=False)
    return {"rows": int(len(sheet)), "by_stratum": {k: int((sheet.stratum == k).sum()) for k in QUALITATIVE_QUOTA}}


def analyse_persistence(events_path: Path) -> dict:
    """Kaplan-Meier survival by indicator and at PR level, on the simple random sample."""
    ev = pd.read_csv(events_path)
    if "in_random_sample" in ev.columns:
        ev = ev[ev["in_random_sample"] == 1]
    cps = (90, 365)
    by_ind = {}
    for ind, sub in ev.groupby("indicator_id"):
        if len(sub) < 30:
            continue
        s = km_survival_at(sub["duration_days"].to_numpy(float), sub["event_removed"].to_numpy(float), cps)
        by_ind[str(ind)] = {"instances": int(len(sub)), "prs": int(sub["pr_id"].nunique()), "surv_90d": _r(s[0], 1), "surv_365d": _r(s[1], 1)}
    # PR level: removed only when every indicator in the PR is gone; otherwise censored.
    g = ev.groupby("pr_id")
    pr_event = g["event_removed"].min().to_numpy(float)
    pr_dur = g["duration_days"].max().to_numpy(float)
    s = km_survival_at(pr_dur, pr_event, cps)
    return {
        "by_indicator": by_ind,
        "pr_level": {"prs": int(len(pr_event)), "surv_90d": _r(s[0], 1), "surv_365d": _r(s[1], 1)},
    }


def analyse_persistence_models(frames: Mapping[str, Any], prs: pd.DataFrame, pr_level: Mapping[str, Any]) -> dict:
    """Hazard model, removal modes, and exclusion bounds for the persistence sample (needs the cached clones)."""
    events = pd.read_csv(RAW_RESULTS_DIR / "persistence_events.csv")
    clone_root = CACHE_DIR / "rq4_clones"
    if not clone_root.exists():
        return {}
    merged_at = {int(r.id): str(r.merged_at) for r in prs[prs["merged_at"].notna()].itertuples(index=False)}
    changed_loc = {int(r.pr_id): int(r.changed_loc) for r in frames["agent_cov"].itertuples(index=False)}
    activity = repo_activity(events, merged_at, clone_root)
    summary = json.loads((RAW_RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))["persistence"]
    return {
        "persistence_hazard": hazard_model(events, activity, changed_loc),
        "persistence_removal_modes": removal_modes(events, _by_pr(frames["agent_dets"]), merged_at, clone_root),
        "persistence_exclusion": exclusion_bounds(
            summary["random_sample_prs"], summary["random_sample_cloned_prs"], pr_level["surv_365d"]
        ),
        "persistence_follow_up": {
            "censored_before_365d": int(((events["event_removed"] == 0) & (events["duration_days"] < 365)).sum()),
        },
    }


def run_robustness(frames_dir: Path | None = None, out_path: Path | None = None) -> dict:
    from risk_escape.data.aidev import load_pull_requests, load_review_comments

    frames_dir = frames_dir or (RAW_RESULTS_DIR.parent / "frames_run" / "frames")
    out_path = out_path or (RAW_RESULTS_DIR / "robustness.json")
    with (frames_dir / "frames.pkl").open("rb") as fh:
        frames = pickle.load(fh)
    prs = load_pull_requests()
    esc, ctx = escape_arms(frames)
    result: dict[str, Any] = {}
    result.update(analyse_escape(frames, esc, ctx))
    result["outdated_comments"] = analyse_outdated(frames, ctx)
    result["matched_pairs"] = analyse_pairs(frames)
    result["within_repo_checks"] = analyse_within_repo(frames)
    result["review_funnel"] = analyse_funnel(frames, esc, prs)
    result["alert_burden"] = analyse_alert_burden(frames, esc)
    raw_comments = load_review_comments()
    result["bot_coverage"] = analyse_bots(frames, ctx, prs, raw_comments)
    result["provenance"] = analyse_provenance(frames, ctx, prs, raw_comments)
    result["qualitative_sheet"] = write_qualitative_sheet(frames, esc, ctx, prs, RAW_RESULTS_DIR.parent.parent / "validation" / "qualitative_escape_sample.csv")
    result["persistence_by_indicator"] = analyse_persistence(RAW_RESULTS_DIR / "persistence_events.csv")
    result["time_ordering"] = analyse_time_ordering(frames, ctx)
    result.update(analyse_persistence_models(frames, prs, result["persistence_by_indicator"]["pr_level"]))
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    run_robustness()

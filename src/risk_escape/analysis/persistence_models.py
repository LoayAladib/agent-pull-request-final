"""Persistence beyond Kaplan-Meier curves: a hazard model, how instances were removed, and bounds.

The main persistence analysis records whether a flagged line is still present at 30, 90, 180, and
365 days. This module adds three things from the same events and the cached clones:

* ``hazard_model``: a discrete-time proportional-hazards model (complementary log-log link) for
  removal, with review status, repository activity after the merge, PR size, and indicator, and
  repository-clustered standard errors. Durations are known only to the checkpoint interval, so
  the grouped-time model is the appropriate form of the Cox model. statsmodels offers no frailty
  term, so within-repository dependence is handled by the cluster-robust variance.
* ``removal_modes``: for every removed instance, whether the file was gone at the checkpoint or the
  file was still there and the indicator had been edited out, with indicator-specific detail for
  D7 (version changed or package dropped) and W3 (pinned to a commit SHA or reference dropped).
* ``exclusion_bounds``: bounds on PR-level persistence for sampled PRs that could not be traced.
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import statsmodels.api as sm

from risk_escape.analysis.persistence import _git, _indicator_present_in_file, _parse_iso
from risk_escape.config import FROZEN_INDICATORS, OBSERVATION_CUTOFF
from risk_escape.detectors.base import normalize_path
from risk_escape.detectors.rc1_deps import _parse_manifest_lines
from risk_escape.detectors.rc3_cicd import SHA40_RE, USES_ACTION_RE

CHECKPOINTS = (30, 90, 180, 365)


def _clone_dir(root: Path, repo: str) -> Path:
    return root / repo.replace("/", "__")


def repo_activity(events: pd.DataFrame, merged_at: Mapping[int, str], clone_root: Path) -> dict[int, int]:
    """Commits on the default branch in the 365 days after each PR was merged."""
    pairs = events[["pr_id", "repo"]].drop_duplicates()

    def _count(pr_id: int, repo: str) -> tuple[int, int]:
        start = _parse_iso(str(merged_at[pr_id]))
        end = min(start + timedelta(days=365), _parse_iso(OBSERVATION_CUTOFF))
        try:
            res = _git(
                ["rev-list", "--count", f"--since={start.isoformat()}", f"--before={end.isoformat()}", "HEAD"],
                cwd=_clone_dir(clone_root, repo),
                timeout=60,
            )
            return pr_id, int(res.stdout.strip() or 0) if res.returncode == 0 else 0
        except (subprocess.TimeoutExpired, ValueError, FileNotFoundError):
            return pr_id, 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(lambda r: _count(int(r.pr_id), str(r.repo)), pairs.itertuples(index=False)))


def _person_period(df: pd.DataFrame) -> pd.DataFrame:
    """One row per unit and checkpoint interval at risk; ``y`` marks removal in that interval."""
    parts = []
    for cp in CHECKPOINTS:
        at_risk = df[df["duration_days"] >= cp].copy()
        at_risk["interval"] = cp
        at_risk["y"] = ((at_risk["duration_days"] == cp) & (at_risk["event_removed"] == 1)).astype(float)
        parts.append(at_risk)
    return pd.concat(parts, ignore_index=True)


def _fit_hazard(pp: pd.DataFrame, with_indicator: bool) -> dict:
    x = pd.get_dummies(pp["interval"].astype(str), prefix="t", dtype=float)
    x["localised"] = (pp["review_status"] == "localized").astype(float)
    x["unreviewed"] = (pp["review_status"] == "unreviewed").astype(float)
    x["log_activity"] = np.log1p(pp["activity"].astype(float))
    x["log_loc"] = np.log1p(pp["changed_loc"].astype(float))
    if with_indicator:
        ind = pd.get_dummies(pp["indicator_id"].astype(str), prefix="ind", dtype=float)
        x = pd.concat([x, ind.drop(columns=[ind.sum().idxmax()])], axis=1)
    x = x.loc[:, x.std(ddof=0) > 0]
    res = sm.GLM(pp["y"], x, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(pp["repo"])[0]}
    )
    ci = res.conf_int()
    terms = {}
    for name in ("localised", "unreviewed", "log_activity", "log_loc"):
        terms[name] = {
            "hr": round(float(np.exp(res.params[name])), 2),
            "ci": [round(float(np.exp(ci.loc[name, 0])), 2), round(float(np.exp(ci.loc[name, 1])), 2)],
            "p": float(res.pvalues[name]),
        }
    return {"rows": int(len(pp)), "events": int(pp["y"].sum()), "repos": int(pp["repo"].nunique()), "terms": terms}


def hazard_model(events: pd.DataFrame, activity: Mapping[int, int], changed_loc: Mapping[int, int]) -> dict:
    """Hazard ratios for removal. The reference review status is reviewed without a nearby comment."""
    ev = events.copy()
    ev["activity"] = ev["pr_id"].map(activity).fillna(0)
    ev["changed_loc"] = ev["pr_id"].map(changed_loc).fillna(0)
    instance = _fit_hazard(_person_period(ev), with_indicator=True)
    instance["instances"] = int(len(ev))
    instance["prs"] = int(ev["pr_id"].nunique())

    # PR level: a PR is cleared at the checkpoint by which every one of its instances is gone.
    g = ev.groupby("pr_id")
    pr = pd.DataFrame(
        {
            "repo": g["repo"].first(),
            "review_status": g["review_status"].first(),
            "activity": g["activity"].first(),
            "changed_loc": g["changed_loc"].first(),
            "event_removed": g["event_removed"].min(),
            "duration_days": g["duration_days"].max(),
        }
    ).reset_index()
    pr_level = _fit_hazard(_person_period(pr), with_indicator=False)
    pr_level["prs"] = int(len(pr))
    static = ev.drop_duplicates("pr_id")
    return {
        "instance_level": instance,
        "pr_level": pr_level,
        "activity_commits_median": float(static["activity"].median()),
        "prs_in_repos_without_commits_pct": round(100 * float((static["activity"] == 0).mean()), 1),
    }


def _mode(det: Any, content: str | None) -> str:
    if content is None:
        return "file_gone"
    ind = det.indicator_id
    lines = content.splitlines()
    if ind == "D7":
        pkg = det.metadata.get("package", "").lower()
        parsed = _parse_manifest_lines(det.file_path, [(i + 1, 1, len(lines), ln) for i, ln in enumerate(lines)])
        return "version_changed" if any(d.name.lower() == pkg for d in parsed) else "package_dropped"
    if ind == "W3":
        target = det.metadata.get("action_ref", "").split("@")[0]
        for ln in lines:
            m = USES_ACTION_RE.match(ln)
            if m and target and target in m.group("ref") and "@" in m.group("ref") and SHA40_RE.match(m.group("ref").rsplit("@", 1)[1]):
                return "pinned_to_sha"
        return "reference_dropped"
    return "edited_out"


def removal_modes(
    events: pd.DataFrame,
    dets_by_pr: Mapping[int, list],
    merged_at: Mapping[int, str],
    clone_root: Path,
) -> dict:
    """Classify how each removed instance in the random sample disappeared."""
    cutoff = _parse_iso(OBSERVATION_CUTOFF)
    ev = events[events["in_random_sample"] == 1] if "in_random_sample" in events.columns else events
    jobs: dict[str, list[tuple[int, pd.DataFrame]]] = {}
    for pr_id, sub in ev.groupby("pr_id", sort=False):
        jobs.setdefault(str(sub["repo"].iloc[0]), []).append((int(pr_id), sub))
    misaligned = 0

    def _repo(repo: str, prs: list[tuple[int, pd.DataFrame]]) -> tuple[list[tuple[str, str]], int]:
        repo_dir = _clone_dir(clone_root, repo)
        out: list[tuple[str, str]] = []
        bad = 0
        blobs: dict[str, str | None] = {}
        for pr_id, sub in prs:
            dets = [d for d in dets_by_pr.get(pr_id, []) if d.indicator_id in FROZEN_INDICATORS]
            if len(dets) != len(sub) or any(d.indicator_id != i for d, i in zip(dets, sub["indicator_id"])):
                bad += 1
                continue
            merge_dt = _parse_iso(str(merged_at[pr_id]))
            shas: dict[int, str] = {}
            for det, row in zip(dets, sub.itertuples(index=False)):
                if row.event_removed != 1:
                    continue
                cp = int(row.duration_days)
                if cp not in shas:
                    target = merge_dt + timedelta(days=cp)
                    res = _git(["rev-list", "-n", "1", f"--before={min(target, cutoff).isoformat()}", "HEAD"], cwd=repo_dir, timeout=30)
                    shas[cp] = res.stdout.strip()
                path = normalize_path(det.file_path)
                key = f"{shas[cp]}:{path}"
                if key not in blobs:
                    try:
                        oid = _git(["rev-parse", "--verify", "--quiet", key], cwd=repo_dir, timeout=30)
                        if oid.returncode != 0 or not oid.stdout.strip():
                            blobs[key] = None
                        else:
                            show = _git(["cat-file", "-p", oid.stdout.strip()], cwd=repo_dir, timeout=120)
                            blobs[key] = show.stdout if show.returncode == 0 else None
                    except (subprocess.TimeoutExpired, UnicodeDecodeError):
                        blobs[key] = None
                content = blobs[key]
                if content is not None and _indicator_present_in_file(det, content):
                    out.append((det.indicator_id, "inconsistent"))
                else:
                    out.append((det.indicator_id, _mode(det, content)))
        return out, bad

    rows: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for part, bad in pool.map(lambda kv: _repo(*kv), sorted(jobs.items())):
            rows.extend(part)
            misaligned += bad
    df = pd.DataFrame(rows, columns=["indicator", "mode"])
    by_ind: dict[str, dict] = {}
    for ind, sub in df.groupby("indicator"):
        counts = sub["mode"].value_counts()
        n = int(len(sub))
        by_ind[str(ind)] = {
            "removed": n,
            "file_gone": int(counts.get("file_gone", 0)),
            "file_gone_pct": round(100 * counts.get("file_gone", 0) / n, 1),
            **{k: int(v) for k, v in counts.items() if k != "file_gone"},
        }
    total = int(len(df))
    gone = int((df["mode"] == "file_gone").sum())
    return {
        "removed_instances": total,
        "file_gone": gone,
        "file_gone_pct": round(100 * gone / max(total, 1), 1),
        "inconsistent": int((df["mode"] == "inconsistent").sum()),
        "prs_not_aligned": misaligned,
        "by_indicator": by_ind,
    }


def exclusion_bounds(sampled: int, traced: int, pr_level_survival_pct: float) -> dict:
    """PR-level one-year persistence if every untraced PR had been cleared, or had kept its risk."""
    missing = sampled - traced
    kept = pr_level_survival_pct / 100 * traced
    return {
        "sampled_prs": int(sampled),
        "traced_prs": int(traced),
        "untraced_prs": int(missing),
        "untraced_pct": round(100 * missing / sampled, 1),
        "lower_pct": round(100 * kept / sampled, 1),
        "upper_pct": round(100 * (kept + missing) / sampled, 1),
    }

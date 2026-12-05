"""RQ4: Post-merge persistence forward tracking via git partial clones and Kaplan-Meier survival."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from risk_escape.config import FROZEN_INDICATORS, INDICATOR_CATEGORY, OBSERVATION_CUTOFF
from risk_escape.detectors.base import Detection, normalize_path
from risk_escape.detectors.rc1_deps import is_unpinned_spec, manifest_ecosystem, _parse_manifest_lines
from risk_escape.detectors.rc3_cicd import USES_ACTION_RE, SHA40_RE, WRITE_ALL_RE, WRITE_SCOPE_RE
from risk_escape.detectors.rc4_controls import C1_SUPPRESSION_RE, C2_TEST_SKIP_RE
from risk_escape.detectors.rc2_secrets import HIGH_CONFIDENCE_SECRET_PATTERNS, GENERIC_SECRET_ASSIGN_RE, SENSITIVE_FILENAME_RE


def _parse_iso(ts: str) -> datetime:
    s = ts.replace("Z", "+00:00")
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def _git(cmd: list[str], cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    return subprocess.run(
        ["git", *cmd],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _indicator_present_in_file(det: Detection, content: str | None) -> bool:
    """Check whether a merged indicator remains detectable in a checkpoint file snapshot."""
    if content is None:
        return False
    ind = det.indicator_id
    lines = content.splitlines()
    if ind == "S3":
        return bool(SENSITIVE_FILENAME_RE.match(Path(normalize_path(det.file_path)).name))
    if ind == "S1":
        for _rn, pat in HIGH_CONFIDENCE_SECRET_PATTERNS:
            if pat.search(content):
                return True
        return bool(GENERIC_SECRET_ASSIGN_RE.search(content))
    if ind == "W1":
        return any(WRITE_ALL_RE.match(ln) or WRITE_SCOPE_RE.match(ln) for ln in lines)
    if ind == "W3":
        target = det.metadata.get("action_ref", "").split("@")[0]
        for ln in lines:
            m = USES_ACTION_RE.match(ln)
            if m:
                ref = m.group("ref")
                if target and target not in ref:
                    continue
                if "@" in ref and not SHA40_RE.match(ref.rsplit("@", 1)[1]):
                    return True
        return False
    if ind == "C1":
        return any(C1_SUPPRESSION_RE.search(ln) for ln in lines)
    if ind == "C2":
        return any(C2_TEST_SKIP_RE.search(ln) for ln in lines)
    if ind in {"D1", "D2", "D3", "D7"}:
        pkg = det.metadata.get("package", "").lower()
        tuples = [(i + 1, 1, len(lines), ln) for i, ln in enumerate(lines)]
        parsed = _parse_manifest_lines(det.file_path, tuples)
        if not pkg:
            return bool(parsed)
        matching = [d for d in parsed if d.name.lower() == pkg]
        if not matching:
            return False
        if ind == "D2":
            eco = manifest_ecosystem(det.file_path)
            return any(is_unpinned_spec(eco, d.spec) for d in matching)
        if ind == "D7":
            ver = det.metadata.get("version", "")
            return any(ver and ver in d.spec for d in matching)
        return True
    # Fallback snippet check
    return det.snippet.strip() in content


def kaplan_meier_at_checkpoints(
    events_df: pd.DataFrame,
    checkpoints: tuple[int, ...] = (30, 90, 180, 365),
) -> dict:
    """
    Compute exact Kaplan-Meier product-limit survival probabilities (surviving risk)
    by indicator category, guaranteeing survival(t) + cumulative_removed_km(t) == 100%.

    When an ``in_random_sample`` column is present, overall and per-category curves use only the
    simple random sample; review-attention curves use every sampled PR, because the reviewed
    supplement is a random draw within each review stratum.
    """
    if events_df.empty:
        return {"overall": {}, "by_category": {}}
    population = events_df
    if "in_random_sample" in events_df.columns:
        population = events_df[events_df["in_random_sample"] == 1]

    def _km_curve(sub: pd.DataFrame) -> dict:
        times = sorted(set(sub["duration_days"].tolist()))
        n_at_risk = len(sub)
        surv = 1.0
        curve: list[tuple[int, float]] = [(0, 1.0)]
        for t in times:
            at_t = sub[sub["duration_days"] == t]
            d = int(at_t["event_removed"].sum())
            c = int((1 - at_t["event_removed"]).sum())
            if n_at_risk > 0 and d > 0:
                surv *= 1.0 - (d / n_at_risk)
            curve.append((int(t), float(surv)))
            n_at_risk -= d + c

        def _surv_at(day: int) -> float:
            val = 1.0
            for ct, cs in curve:
                if ct <= day:
                    val = cs
                else:
                    break
            return round(100.0 * val, 1)

        out = {
            "n_instances": int(len(sub)),
            "n_removed": int(sub["event_removed"].sum()),
            "n_censored": int((1 - sub["event_removed"]).sum()),
            "raw_removed_pct": round(100.0 * float(sub["event_removed"].mean()), 1),
        }
        for cp in checkpoints:
            s_pct = _surv_at(cp)
            out[f"surv_{cp}d_pct"] = s_pct
            out[f"removed_km_{cp}d_pct"] = round(100.0 - s_pct, 1)
        return out

    by_cat = {}
    for cat in ("RC1", "RC2", "RC3", "RC4"):
        sub = population[population["category"] == cat]
        if not sub.empty:
            by_cat[cat] = _km_curve(sub)

    by_attention = {}
    if "review_status" in events_df.columns:
        for st in ("localized", "escaped_reviewed", "unreviewed"):
            sub = events_df[events_df["review_status"] == st]
            if not sub.empty:
                by_attention[st] = _km_curve(sub)

    return {
        "overall": _km_curve(population) if not population.empty else {},
        "by_category": by_cat,
        "by_review_attention": by_attention,
    }


def km_survival_at(durations: np.ndarray, events: np.ndarray, checkpoints: tuple[int, ...]) -> np.ndarray:
    """Kaplan-Meier survival (percent) at each checkpoint."""
    if len(durations) == 0:
        return np.full(len(checkpoints), np.nan)
    times, inv = np.unique(durations, return_inverse=True)
    d = np.bincount(inv, weights=events, minlength=len(times))
    n_t = np.bincount(inv, minlength=len(times))
    at_risk = len(durations) - np.concatenate([[0], np.cumsum(n_t)[:-1]])
    surv = np.cumprod(np.where(at_risk > 0, 1.0 - d / np.maximum(at_risk, 1), 1.0))
    out = []
    for cp in checkpoints:
        idx = np.searchsorted(times, cp, side="right") - 1
        out.append(100.0 * (surv[idx] if idx >= 0 else 1.0))
    return np.array(out)


def km_cluster_bootstrap(
    events_df: pd.DataFrame,
    checkpoints: tuple[int, ...] = (30, 90, 180, 365),
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Percentile CIs for KM survival, resampling PRs (instances within a PR are not independent).

    Overall and category strata use the random sample; review strata use all sampled PRs.
    Differences between review strata are reported as localized minus each other stratum.
    """
    if events_df.empty:
        return {}
    rng = np.random.default_rng(seed)
    dur = events_df["duration_days"].to_numpy(dtype=float)
    ev = events_df["event_removed"].to_numpy(dtype=float)
    rand = events_df["in_random_sample"].to_numpy(dtype=bool) if "in_random_sample" in events_df else np.ones(len(events_df), bool)
    cat = events_df["category"].to_numpy()
    rev = events_df["review_status"].to_numpy() if "review_status" in events_df else np.array(["unreviewed"] * len(events_df))
    pr_rows = list(events_df.groupby("pr_id").indices.values())

    strata: dict[str, np.ndarray] = {"overall": rand}
    for c in ("RC1", "RC2", "RC3", "RC4"):
        strata[c] = rand & (cat == c)
    for r in ("localized", "escaped_reviewed", "unreviewed"):
        strata[r] = rev == r

    samples = {k: [] for k in strata}
    for _ in range(n_boot):
        idx = np.concatenate([pr_rows[i] for i in rng.integers(0, len(pr_rows), len(pr_rows))])
        for k, mask in strata.items():
            m = mask[idx]
            samples[k].append(km_survival_at(dur[idx][m], ev[idx][m], checkpoints))

    def _ci(arr: np.ndarray) -> list[list[float]]:
        return [[round(float(np.nanpercentile(arr[:, j], 2.5)), 1), round(float(np.nanpercentile(arr[:, j], 97.5)), 1)] for j in range(arr.shape[1])]

    out: dict = {"n_boot": n_boot, "unit": "pr", "checkpoints_days": list(checkpoints), "ci": {}}
    arrays = {k: np.array(v) for k, v in samples.items()}
    for k, arr in arrays.items():
        if strata[k].any():
            out["ci"][k] = _ci(arr)
    diffs = {}
    for other in ("escaped_reviewed", "unreviewed"):
        if strata["localized"].any() and strata[other].any():
            point = km_survival_at(dur[strata["localized"]], ev[strata["localized"]], checkpoints) - km_survival_at(
                dur[strata[other]], ev[strata[other]], checkpoints
            )
            d = arrays["localized"] - arrays[other]
            diffs[f"localized_minus_{other}"] = {
                "estimate": [round(float(x), 1) for x in point],
                "ci": _ci(d),
            }
    out["review_differences"] = diffs
    return out


def run_persistence_study(
    sampled_prs: pd.DataFrame,
    detections_by_pr: dict[int, list[Detection]],
    pr_review_status: dict[int, str] | None = None,
    checkpoints: tuple[int, ...] = (30, 90, 180, 365),
    cutoff_iso: str = OBSERVATION_CUTOFF,
    clone_timeout_s: int = 120,
    clone_cache_dir: Path | None = None,
    random_sample_ids: set[int] | None = None,
    track_workers: int = 12,
) -> tuple[pd.DataFrame, dict]:
    """
    Forward-track merged indicators on sampled PRs using blobless partial git clones.

    For each PR, resolves the default-branch commit nearest merged_at + each checkpoint,
    right-censoring at cutoff_iso. An indicator counts as removed at the first checkpoint where
    its file is absent or no longer contains it; blobs are fetched once per distinct object id. random_sample_ids marks the simple random sample used for
    overall estimates; other sampled PRs are the reviewed-stratum supplement.
    """
    cutoff_dt = _parse_iso(cutoff_iso)
    rows: list[dict] = []
    cloned_prs = 0
    cloned_repos: set[str] = set()
    failed_prs = 0

    def _run_with_dir(root_dir: Path) -> None:
        nonlocal cloned_prs, failed_prs
        root_dir.mkdir(parents=True, exist_ok=True)
        unique_repos = sorted({str(pr.repo_full_name) for pr in sampled_prs.itertuples(index=False)})
        repo_dirs: dict[str, Path | None] = {}

        def _clone_one(repo_name: str) -> tuple[str, Path | None]:
            dest = root_dir / repo_name.replace("/", "__")
            if (dest / ".git").exists():
                return repo_name, dest
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            url = f"https://github.com/{repo_name}.git"
            try:
                res = _git(
                    ["clone", "--filter=blob:none", "--no-checkout", "--quiet", url, str(dest)],
                    cwd=root_dir,
                    timeout=clone_timeout_s,
                )
                if res.returncode == 0:
                    return repo_name, dest
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                return repo_name, None
            except subprocess.TimeoutExpired:
                if dest.exists():
                    shutil.rmtree(dest, ignore_errors=True)
                return repo_name, None

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_clone_one, r) for r in unique_repos]
            for idx_r, fut in enumerate(as_completed(futs), 1):
                rname, rpath = fut.result()
                repo_dirs[rname] = rpath
                if idx_r % 25 == 0 or idx_r == len(unique_repos):
                    ok_n = sum(1 for v in repo_dirs.values() if v is not None)
                    print(f"  RQ4 clone progress: {idx_r}/{len(unique_repos)} repos attempted (ok={ok_n})", flush=True)

        prs_by_repo: dict[str, list] = {}
        for pr in sampled_prs.itertuples(index=False):
            prs_by_repo.setdefault(str(pr.repo_full_name), []).append(pr)

        def _track_repo(repo: str, prs: list) -> tuple[list[dict], int, int]:
            repo_dir = repo_dirs.get(repo)
            repo_rows: list[dict] = []
            n_ok = n_failed = 0
            blob_text: dict[str, str | None] = {}

            def _blob_id(sha: str, path: str) -> str | None:
                res = _git(["rev-parse", "--verify", "--quiet", f"{sha}:{path}"], cwd=repo_dir, timeout=15)
                return (res.stdout.strip() or None) if res.returncode == 0 else None

            def _blob_content(oid: str) -> str | None:
                if oid not in blob_text:
                    try:
                        show = _git(["cat-file", "-p", oid], cwd=repo_dir, timeout=60)
                        blob_text[oid] = show.stdout if show.returncode == 0 else None
                    except (subprocess.TimeoutExpired, UnicodeDecodeError):
                        blob_text[oid] = None
                return blob_text[oid]

            for pr in prs:
                pr_id = int(pr.id)
                dets = [d for d in detections_by_pr.get(pr_id, []) if d.indicator_id in FROZEN_INDICATORS]
                if not dets:
                    continue
                if repo_dir is None:
                    n_failed += 1
                    continue

                merge_dt = _parse_iso(str(pr.merged_at))
                max_days = max(1, int((cutoff_dt - merge_dt).total_seconds() // 86400))

                cp_shas: dict[int, str] = {}
                for cp in checkpoints:
                    target_dt = merge_dt + timedelta(days=cp)
                    if target_dt > cutoff_dt:
                        continue
                    res = _git(["rev-list", "-n", "1", f"--before={target_dt.isoformat()}", "HEAD"], cwd=repo_dir, timeout=15)
                    sha = res.stdout.strip()
                    if sha:
                        cp_shas[cp] = sha
                if min(checkpoints) not in cp_shas:
                    n_failed += 1
                    continue

                n_ok += 1
                rev_status = (pr_review_status or {}).get(pr_id, "unreviewed")
                sorted_cps = sorted(cp_shas)
                oid_cache: dict[tuple[int, str], str | None] = {}
                present_cache: dict[tuple[int, str], bool] = {}
                for det in dets:
                    norm_path = normalize_path(det.file_path)
                    det_key = id(det)
                    removed_day: int | None = None
                    for cp in sorted_cps:
                        if (cp, norm_path) not in oid_cache:
                            try:
                                oid_cache[(cp, norm_path)] = _blob_id(cp_shas[cp], norm_path)
                            except subprocess.TimeoutExpired:
                                oid_cache[(cp, norm_path)] = None
                        oid = oid_cache[(cp, norm_path)]
                        if oid is None:
                            present = False
                        elif (det_key, oid) in present_cache:
                            present = present_cache[(det_key, oid)]
                        else:
                            present = _indicator_present_in_file(det, _blob_content(oid))
                            present_cache[(det_key, oid)] = present
                        if not present:
                            removed_day = cp
                            break
                    repo_rows.append(
                        {
                            "pr_id": pr_id,
                            "repo": repo,
                            "indicator_id": det.indicator_id,
                            "category": INDICATOR_CATEGORY[det.indicator_id],
                            "review_status": rev_status,
                            "file_path": norm_path,
                            "duration_days": removed_day if removed_day is not None else min(max_days, sorted_cps[-1]),
                            "event_removed": 1 if removed_day is not None else 0,
                            "censored_at_cutoff": 0 if removed_day is not None else 1,
                            "in_random_sample": 1 if random_sample_ids is None or pr_id in random_sample_ids else 0,
                        }
                    )
            return repo_rows, n_ok, n_failed

        with ThreadPoolExecutor(max_workers=track_workers) as pool:
            futs = {pool.submit(_track_repo, r, p): r for r, p in sorted(prs_by_repo.items())}
            for idx_r, fut in enumerate(as_completed(futs), 1):
                repo_rows, n_ok, n_failed = fut.result()
                if n_ok:
                    cloned_repos.add(futs[fut])
                rows.extend(repo_rows)
                cloned_prs += n_ok
                failed_prs += n_failed
                if idx_r % 50 == 0 or idx_r == len(futs):
                    print(f"  RQ4 tracking progress: {idx_r}/{len(futs)} repos, {len(rows)} instances", flush=True)

    if clone_cache_dir is not None:
        _run_with_dir(clone_cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="risk_escape_rq4_") as tmp:
            _run_with_dir(Path(tmp))

    events_df = pd.DataFrame(rows)
    km = kaplan_meier_at_checkpoints(events_df, checkpoints=checkpoints)
    random_n = len(sampled_prs) if random_sample_ids is None else len(random_sample_ids)
    random_events = events_df[events_df["in_random_sample"] == 1] if not events_df.empty else events_df
    summary = {
        "sampled_prs": int(len(sampled_prs)),
        "random_sample_prs": int(random_n),
        "supplement_prs": int(len(sampled_prs) - random_n),
        "random_sample_cloned_prs": int(random_events["pr_id"].nunique()) if not random_events.empty else 0,
        "random_sample_instances": int(len(random_events)),
        "checkpoints_days": list(checkpoints),
        "cutoff": cutoff_iso,
        "cloned_prs": cloned_prs,
        "cloned_repos": len(cloned_repos),
        "failed_prs": failed_prs,
        "n_instances": int(len(events_df)),
        "kaplan_meier": km,
        "bootstrap": km_cluster_bootstrap(events_df, checkpoints=checkpoints) if not events_df.empty else {},
    }
    return events_df, summary

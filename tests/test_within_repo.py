from __future__ import annotations

import numpy as np
import pandas as pd

from risk_escape.analysis.within_repo import within_repo_prevalence
from risk_escape.config import FROZEN_INDICATORS


def _frame(n: int, rate: float, rng: np.random.Generator, agent: str | None) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "repo": rng.choice([f"o/r{i}" for i in range(20)], size=n),
            "changed_loc": rng.integers(1, 2000, size=n),
            "files_changed": rng.integers(1, 30, size=n),
            "touches_manifest_or_ci": rng.integers(0, 2, size=n).astype(bool),
            "task_type": rng.choice(["feat", "fix", "docs"], size=n),
            "created_quarter": rng.choice(["2025Q1", "2025Q2"], size=n),
        }
    )
    df["has_any_frozen"] = (rng.random(n) < rate).astype(int)
    for ind in FROZEN_INDICATORS:
        df[f"has_{ind}"] = (rng.random(n) < rate / 3).astype(int)
    if agent is not None:
        df["agent"] = agent
    return df


def test_within_repo_detects_elevated_agent_rate():
    rng = np.random.default_rng(0)
    agents = pd.concat([_frame(3000, 0.30, rng, "Codex"), _frame(1500, 0.30, rng, "Devin")], ignore_index=True)
    humans = _frame(3000, 0.10, rng, None)
    res = within_repo_prevalence(agents, humans)
    term = res["any_indicator"]["terms"][0]
    assert res["any_indicator"]["status"] == "ok"
    assert term["or"] > 2.5 and term["p"] < 1e-6
    names = {t["term"] for t in res["per_agent_any_indicator"]["terms"]}
    assert names == {"agent_Codex", "agent_Devin"}


def test_within_repo_null_effect_is_near_one():
    rng = np.random.default_rng(1)
    res = within_repo_prevalence(_frame(4000, 0.12, rng, "Codex"), _frame(4000, 0.12, rng, None))
    term = res["any_indicator"]["terms"][0]
    assert term["ci"][0] < 1.0 < term["ci"][1]


def test_total_effect_captures_risk_carried_by_change_type():
    rng = np.random.default_rng(2)
    agents = _frame(4000, 0.0, rng, "Codex")
    humans = _frame(4000, 0.0, rng, None)
    agents["touches_manifest_or_ci"] = rng.random(len(agents)) < 0.6
    humans["touches_manifest_or_ci"] = rng.random(len(humans)) < 0.2
    for df in (agents, humans):
        df["has_any_frozen"] = (rng.random(len(df)) < np.where(df["touches_manifest_or_ci"], 0.30, 0.05)).astype(int)
    res = within_repo_prevalence(agents, humans)
    adjusted = res["any_indicator"]["terms"][0]
    total = res["any_indicator_total"]["terms"][0]
    assert adjusted["ci"][0] < 1.0 < adjusted["ci"][1]
    assert total["or"] > 1.8 and total["p"] < 1e-6

"""Two one-sided tests (TOST) for equivalence of matched agent vs. human risk prevalence.

The CEM summary reports marginal counts for each arm (1:1 matched pairs). We use an
unpaired two-proportion TOST on those marginals. Pairing is ignored, which is a
conservative choice when matched outcomes are positively correlated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MARGINS_PP: tuple[float, ...] = (2.0, 3.0, 5.0)
ALPHA = 0.05


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tost_two_proportions(x_agent: int, x_human: int, n: int, margin_pp: float, alpha: float = ALPHA) -> dict[str, Any]:
    """Test H0: |p_agent - p_human| >= margin against H1: |diff| < margin."""
    if n <= 0:
        raise ValueError("n must be positive")
    p_a = x_agent / n
    p_h = x_human / n
    diff = p_a - p_h
    se = math.sqrt(p_a * (1 - p_a) / n + p_h * (1 - p_h) / n)
    margin = margin_pp / 100.0
    if se == 0:
        p_tost = 0.0 if abs(diff) < margin else 1.0
        z_low = z_up = float("inf") if abs(diff) < margin else 0.0
    else:
        z_low = (diff + margin) / se
        z_up = (diff - margin) / se
        p_low = 1.0 - _phi(z_low)
        p_up = _phi(z_up)
        p_tost = max(p_low, p_up)
    z_crit = 1.6448536269514722  # one-sided alpha = 0.05 -> 90% CI
    ci_low = diff - z_crit * se
    ci_high = diff + z_crit * se
    return {
        "margin_pp": margin_pp,
        "diff_pp": round(100 * diff, 3),
        "ci90_pp": [round(100 * ci_low, 3), round(100 * ci_high, 3)],
        "p_tost": round(p_tost, 6),
        "equivalent": bool(p_tost < alpha),
    }


def run_equivalence(summary: dict[str, Any], out_path: Path | None = None) -> dict[str, Any]:
    cem = summary["cem_exact"]
    n = int(cem["n_matched_pairs"])
    overall_agent = round(cem["overall_agent_risky_pct"] / 100.0 * n)
    overall_human = round(cem["overall_human_risky_pct"] / 100.0 * n)
    result: dict[str, Any] = {
        "n_pairs": n,
        "alpha": ALPHA,
        "method": "unpaired two-proportion TOST on CEM marginals (conservative; ignores pairing)",
        "overall_any_indicator": {
            "agent_count": overall_agent,
            "human_count": overall_human,
            "by_margin": [tost_two_proportions(overall_agent, overall_human, n, m) for m in MARGINS_PP],
        },
        "per_indicator": [],
    }
    for row in cem["indicator_rows"]:
        result["per_indicator"].append(
            {
                "id": row["id"],
                "agent_count": int(row["agent_count"]),
                "human_count": int(row["human_count"]),
                "by_margin": [
                    tost_two_proportions(int(row["agent_count"]), int(row["human_count"]), n, m)
                    for m in MARGINS_PP
                ],
            }
        )
    if out_path is not None:
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

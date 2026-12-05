"""Score an independent blinded annotator against the codebook and against the answer key.

Inputs are the blinded sheet with the annotator's column filled in, and the private key.
Outputs precision with Wilson 95% CIs per category, and Cohen's kappa between the annotator
and the codebook. Precision is the annotator's rate of confirmed genuine instances.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from risk_escape.analysis.escape import wilson_ci
from risk_escape.validation.codebook import cohens_kappa


def score_annotations(sheet_path: Path, key_path: Path) -> dict[str, Any]:
    sheet = pd.read_csv(sheet_path, dtype={"annotator_label_1_or_0": "string"})
    key = pd.read_csv(key_path)
    merged = sheet.merge(key, on="item_id", how="inner", validate="one_to_one")
    labelled = merged[merged["annotator_label_1_or_0"].isin(["0", "1"])].copy()
    if labelled.empty:
        raise ValueError("No annotator labels found; fill annotator_label_1_or_0 with 1 or 0.")
    labelled["annotator"] = labelled["annotator_label_1_or_0"].astype(int)
    labelled["codebook"] = labelled["codebook_label"].astype(int)

    def _block(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        tp = int(sub["annotator"].sum())
        _, lo_pct, hi_pct = wilson_ci(tp, n)  # wilson_ci returns percentages
        return {
            "n": n,
            "annotator_tp": tp,
            "precision_pct": round(100 * tp / n, 2),
            "ci95_pct": [round(lo_pct, 2), round(hi_pct, 2)],
            "kappa_vs_codebook": round(cohens_kappa(sub["annotator"].tolist(), sub["codebook"].tolist()), 3),
            "agreement_pct": round(100 * (sub["annotator"] == sub["codebook"]).mean(), 2),
        }

    result: dict[str, Any] = {
        "n_labelled": int(len(labelled)),
        "n_unlabelled": int(len(merged) - len(labelled)),
        "overall": _block(labelled),
        "by_category": {},
    }
    frozen = labelled[labelled["indicator_category"] != "RC5"]
    result["frozen_RC1_RC4"] = _block(frozen) if len(frozen) else None
    for cat, sub in labelled.groupby("indicator_category"):
        result["by_category"][cat] = _block(sub)
    return result

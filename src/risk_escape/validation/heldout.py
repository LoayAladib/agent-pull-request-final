"""Held-out precision sample drawn after the detector rules were frozen, for independent labelling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from risk_escape.config import FROZEN_INDICATORS
from risk_escape.detectors.base import Detection
from risk_escape.validation.codebook import codebook_instrument_label, stratified_validation_sample

ITEM_KEY = ("pr_id", "indicator_id", "file_path", "line_start")


def _keys(df: pd.DataFrame) -> set[tuple]:
    if df is None or df.empty:
        return set()
    return {tuple(str(v) for v in row) for row in df[list(ITEM_KEY)].itertuples(index=False)}


def build_heldout_sheets(
    detections: list[Detection],
    exclude: list[pd.DataFrame],
    out_dir: Path,
    total_n: int = 400,
    min_per_category: int = 60,
    seed: int = 2026,
) -> dict:
    """Write a blinded annotation sheet and a private key for frozen-indicator detections.

    Items already used in any development sample (exclude) are never re-drawn.
    """
    used = set().union(*(_keys(df) for df in exclude)) if exclude else set()
    pool = [
        d
        for d in detections
        if d.indicator_id in FROZEN_INDICATORS
        and (str(d.pr_id), d.indicator_id, d.file_path, str(d.line_start)) not in used
    ]
    sample = stratified_validation_sample(pool, total_n=total_n, min_per_category=min_per_category, seed=seed)
    if sample.empty:
        return {"n_items": 0}
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample["item_id"] = [f"H{i:03d}" for i in range(len(sample))]
    labels = sample.apply(codebook_instrument_label, axis=1, result_type="expand")
    sample["codebook_label"] = labels[0].astype(int)
    sample["codebook_reason"] = labels[1].astype(str)

    out_dir.mkdir(parents=True, exist_ok=True)
    blinded = pd.DataFrame(
        {
            "item_id": sample["item_id"],
            "indicator_category": sample["category"],
            "file_path": sample["file_path"],
            "added_line": sample["snippet"],
            "annotator_label_1_or_0": "",
            "annotator_b_label_1_or_0": "",
            "annotator_note": "",
        }
    )
    key = sample[["item_id", "pr_id", "indicator_id", "codebook_label", "codebook_reason"]]
    blinded_path = out_dir / "annotation_sheet_heldout_blinded.csv"
    key_path = out_dir / "annotation_key_heldout_DO_NOT_SHARE.csv"
    blinded.to_csv(blinded_path, index=False)
    key.to_csv(key_path, index=False)
    return {
        "n_items": int(len(sample)),
        "n_excluded_dev_items": len(used),
        "by_category": {str(k): int(v) for k, v in sample["category"].value_counts().sort_index().items()},
        "codebook_precision_pct": round(100.0 * float(sample["codebook_label"].mean()), 2),
        "blinded_sheet": str(blinded_path),
        "private_key": str(key_path),
        "seed": seed,
    }

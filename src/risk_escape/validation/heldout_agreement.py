"""Score dual-annotator labels on the held-out blinded sample."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from risk_escape.analysis.escape import wilson_ci
from risk_escape.validation.codebook import cohens_kappa


def _adjudicate(a: int, b: int) -> int:
    if a == b:
        return a
    # Conservative: call positive only when both annotators agree it is genuine.
    return 1 if a == 1 and b == 1 else 0


def score_heldout_dual(sheet_path: Path, key_path: Path) -> dict[str, Any]:
    sheet = pd.read_csv(sheet_path, dtype={"annotator_label_1_or_0": "string", "annotator_b_label_1_or_0": "string"})
    key = pd.read_csv(key_path)
    merged = sheet.merge(key, on="item_id", how="inner", validate="one_to_one")
    for col in ("annotator_label_1_or_0", "annotator_b_label_1_or_0"):
        merged[col] = merged[col].astype(str).str.strip()
        merged = merged[merged[col].isin(("0", "1"))]
    if merged.empty:
        raise ValueError("No paired annotator labels on the held-out sheet.")
    a = merged["annotator_label_1_or_0"].astype(int)
    b = merged["annotator_b_label_1_or_0"].astype(int)
    adj = pd.Series([_adjudicate(x, y) for x, y in zip(a, b, strict=True)], index=merged.index)
    cb = merged["codebook_label"].astype(int)

    k_ab = cohens_kappa(a.tolist(), b.tolist())
    k_adj_cb = cohens_kappa(adj.tolist(), cb.tolist())

    def _block(labels: pd.Series) -> dict[str, Any]:
        n = int(len(labels))
        tp = int(labels.sum())
        prec, lo, hi = wilson_ci(tp, n)
        return {"n": n, "n_positive": tp, "precision_pct": round(prec, 2), "ci95_pct": [round(lo, 2), round(hi, 2)]}

    by_cat: dict[str, Any] = {}
    for cat, sub in merged.groupby("indicator_category"):
        sub_adj = adj.loc[sub.index]
        by_cat[str(cat)] = _block(sub_adj)

    frozen = merged[merged["indicator_category"] != "RC5"]
    frozen_adj = adj.loc[frozen.index]

    return {
        "n_items": int(len(merged)),
        "n_disagreements": int((a != b).sum()),
        "agreement_pct": round(100.0 * (a == b).mean(), 1),
        "cohens_kappa_annotators": k_ab,
        "cohens_kappa_adjudicated_vs_codebook": k_adj_cb,
        "annotator_a": _block(a),
        "annotator_b": _block(b),
        "adjudicated": _block(adj),
        "adjudicated_frozen_rc1_rc4": _block(frozen_adj),
        "codebook_reference": _block(cb),
        "by_category_adjudicated": by_cat,
    }
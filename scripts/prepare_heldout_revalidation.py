"""Prepare a private annotation sheet for a new held-out sample."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path

import pandas as pd

from risk_escape.config import FROZEN_INDICATORS
from risk_escape.detectors.base import Detection
from risk_escape.validation.heldout import build_heldout_sheets

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "results/raw/frames/frames.pkl"
OUT = ROOT / "validation/heldout"
TRIPLE = ["pr_id", "indicator_id", "file_path"]
SEED = 2027


def previous_items() -> tuple[set[tuple[str, ...]], list[Path]]:
    samples = sorted((ROOT / "results").glob("**/validation_sample.csv"))
    samples += sorted((ROOT / "backups").glob("*/results_raw/validation_sample.csv"))
    if not samples or ROOT / "results/raw/validation_sample.csv" not in samples:
        raise FileNotFoundError("The original development validation sample is required.")

    used: set[tuple[str, ...]] = set()
    for path in samples:
        df = pd.read_csv(path, dtype=str, usecols=TRIPLE)
        if df.isna().any().any():
            raise ValueError(f"Missing sample identifiers in {path}")
        used.update(map(tuple, df[TRIPLE].itertuples(index=False, name=None)))

    pairs = [
        (ROOT / "validation/annotation_sheet_blinded.csv", ROOT / "validation/annotation_key_DO_NOT_SHARE.csv"),
    ]
    for sheet_path, key_path in pairs:
        sheet = pd.read_csv(sheet_path, dtype=str, usecols=["item_id", "file_path"])
        key = pd.read_csv(key_path, dtype=str, usecols=["item_id", "pr_id", "indicator_id"])
        merged = key.merge(sheet, on="item_id", how="outer", validate="one_to_one", indicator=True)
        if not merged["_merge"].eq("both").all() or merged[TRIPLE].isna().any().any():
            raise ValueError(f"Unmatched or missing previous sample identifiers: {sheet_path}")
        used.update(map(tuple, merged[TRIPLE].itertuples(index=False, name=None)))
        samples.extend((sheet_path, key_path))
    return used, samples


def prepare(detections: list[Detection], used: set[tuple[str, ...]], out: Path, *, total_n: int = 400) -> dict:
    pool = [
        d
        for d in detections
        if d.indicator_id in FROZEN_INDICATORS and (str(d.pr_id), d.indicator_id, d.file_path) not in used
    ]
    available = Counter(d.category for d in pool)
    if any(available[cat] == 0 for cat in ("RC1", "RC2", "RC3", "RC4")):
        raise ValueError(f"No eligible detections in at least one frozen category: {available}")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = build_heldout_sheets(pool, [], out, total_n=total_n, min_per_category=60, seed=SEED)
    if info["n_items"] != total_n or any(
        info["by_category"].get(cat, 0) < min(60, available[cat]) for cat in ("RC1", "RC2", "RC3", "RC4")
    ):
        raise ValueError(f"Insufficient eligible detections for the requested sample: {info}")

    master = pd.read_csv(out / "annotation_sheet_heldout_blinded.csv", keep_default_na=False)
    columns = ["item_id", "indicator_category", "file_path", "added_line", "annotator_label_1_or_0", "annotator_note"]
    master[columns].to_csv(out / "annotator_a.csv", index=False)
    info["eligible_by_category"] = dict(available)
    return info


def main() -> None:
    os.umask(0o077)
    used, sources = previous_items()
    with FRAME.open("rb") as stream:
        frames = pickle.load(stream)
    info = prepare(frames["agent_dets"], used, OUT)
    with FRAME.open("rb") as stream:
        frame_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "frame": str(FRAME.relative_to(ROOT)),
        "frame_sha256": frame_sha256,
        "seed": SEED,
        "sample_size": info["n_items"],
        "category_counts": info["by_category"],
        "eligible_category_counts": info["eligible_by_category"],
        "excluded_pr_indicator_files": len(used),
        "excluded_sources": [str(path.relative_to(ROOT)) for path in sources],
    }
    (OUT / "sample_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {info['n_items']} items; category counts: {info['by_category']}")
    print(f"Private output: {OUT}")


if __name__ == "__main__":
    main()

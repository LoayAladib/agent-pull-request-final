"""Generate local, provisional rule-based suggestions for a blinded sample."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd

from risk_escape.detectors.rc3_cicd import SHA40_RE, USES_ACTION_RE
from risk_escape.validation.guide_label import guide_label

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "validation/heldout/annotator_a.csv"
OUTPUT = ROOT / "validation/heldout/rule_suggestions.csv"


def suggest(category: str, file_path: str, line: str) -> tuple[str, str]:
    if category == "RC2":
        return "", "Manual assessment required; do not test or disclose possible credentials."

    positive = guide_label(category, file_path, line, strict=True)
    if category == "RC1" and positive:
        return "1", "Dependency-like line; verify its role and the surrounding PR context."
    if category == "RC3":
        if positive:
            return "1", "Mutable action reference or write permission; check the surrounding change."
        action = USES_ACTION_RE.match(line.strip())
        if action and file_path.lower().startswith(".github/workflows/"):
            ref = action.group("ref")
            _, separator, version = ref.rpartition("@")
            if ref.startswith(("./", ".github/")) or (
                separator and (SHA40_RE.fullmatch(version) or ref.startswith("docker://") and version.startswith("sha256:"))
            ):
                return "0", "Local or immutable action reference; check the surrounding change."
    if category == "RC4" and positive:
        return "1", "Suppression or skip pattern; check for conditional use or quoted examples."
    return "", "Insufficient evidence from the displayed line; inspect context manually."


def main() -> None:
    os.umask(0o077)
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    if sheet["item_id"].duplicated().any():
        raise ValueError("Annotation item IDs must be unique.")
    counts = {"1": 0, "0": 0, "": 0}
    with OUTPUT.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["item_id", "suggested_label", "reason"])
        writer.writeheader()
        for row in sheet.itertuples(index=False):
            label, reason = suggest(row.indicator_category, row.file_path, row.added_line)
            writer.writerow({"item_id": row.item_id, "suggested_label": label, "reason": reason})
            counts[label] += 1
    print(f"Generated suggestions for {len(sheet)} items: {counts['1']} positive, {counts['0']} negative, {counts['']} uncertain.")
    print(f"Private output: {OUTPUT}")


if __name__ == "__main__":
    main()

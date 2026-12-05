"""Synchronize generated, labelled tables into the IST manuscript."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = re.compile(r"\\begin\{table\}(?:\[[^\]]*\])?.*?\\end\{table\}", re.DOTALL)
LABEL = re.compile(r"\\label\{(tab:[^}]+)\}")


def generated_blocks(text: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    for match in TABLE.finditer(text):
        labels = LABEL.findall(match.group())
        if len(labels) > 1:
            raise ValueError(f"Generated table has multiple labels: {labels}")
        if labels:
            label = labels[0]
            if label in blocks:
                raise ValueError(f"Duplicate generated table label: {label}")
            blocks[label] = match.group()
    return blocks


def sync(manuscript: str, blocks: dict[str, str]) -> tuple[str, list[str]]:
    replaced: list[str] = []

    def replace(match: re.Match[str]) -> str:
        labels = LABEL.findall(match.group())
        matches = [label for label in labels if label in blocks]
        if len(matches) > 1:
            raise ValueError(f"Manuscript table has multiple generated labels: {matches}")
        if not matches:
            return match.group()
        label = matches[0]
        if label in replaced:
            raise ValueError(f"Duplicate manuscript table label: {label}")
        replaced.append(label)
        return blocks[label]

    updated = TABLE.sub(replace, manuscript)
    if "tab:precision" in blocks and "tab:precision" not in replaced:
        for match in TABLE.finditer(updated):
            if "tab:ablation" in LABEL.findall(match.group()):
                updated = updated[:match.start()] + blocks["tab:precision"] + "\n\n" + updated[match.start():]
                replaced.append("tab:precision")
                break
        else:
            raise ValueError("Cannot insert tab:precision: tab:ablation is missing")
    return updated, replaced


def main() -> None:
    manuscript = ROOT / "tex" / "manuscript-ist.tex"
    generated = ROOT / "results" / "generated" / "tables.tex"
    blocks = generated_blocks(generated.read_text(encoding="utf-8"))
    if not blocks:
        raise ValueError(f"No labelled tables found in {generated}")
    updated, replaced = sync(manuscript.read_text(encoding="utf-8"), blocks)
    if not replaced:
        raise ValueError("No generated tables matched the manuscript")
    manuscript.write_text(updated, encoding="utf-8")
    print(f"Synchronized {len(replaced)} tables: {', '.join(replaced)}")


if __name__ == "__main__":
    main()

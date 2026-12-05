from __future__ import annotations

import pandas as pd

from risk_escape.detectors.base import Detection
from risk_escape.validation.heldout import build_heldout_sheets


def _dets() -> list[Detection]:
    out = []
    for pid in range(1, 120):
        out.append(Detection.make("C1", pid, f"src/m{pid}.py", 10, 10, 10, "x = 1  # noqa"))
        out.append(Detection.make("W3", pid, ".github/workflows/ci.yml", 5, 5, 5, "uses: actions/checkout@v4"))
        out.append(Detection.make("P2", pid, f"src/s{pid}.py", 3, 3, 3, "eval(x)"))
        out.append(Detection.make("D7L", pid, "requirements.txt", 2, 2, 2, "urllib3==1.26.4"))
    return out


def test_heldout_excludes_dev_items_and_non_frozen(tmp_path):
    dev = pd.DataFrame(
        [{"pr_id": p, "indicator_id": "C1", "file_path": f"src/m{p}.py", "line_start": 10} for p in range(1, 61)]
    )
    info = build_heldout_sheets(_dets(), [dev], tmp_path, total_n=80, min_per_category=20, seed=7)
    key = pd.read_csv(tmp_path / "annotation_key_heldout_DO_NOT_SHARE.csv")
    sheet = pd.read_csv(tmp_path / "annotation_sheet_heldout_blinded.csv")
    assert info["n_items"] == len(key) == len(sheet)
    assert set(key["indicator_id"]) <= {"C1", "W3"}
    c1_prs = set(key.loc[key["indicator_id"] == "C1", "pr_id"])
    assert not c1_prs & set(range(1, 61))
    assert "indicator_id" not in sheet.columns and "codebook_label" not in sheet.columns
    assert list(sheet["item_id"]) == list(key["item_id"])

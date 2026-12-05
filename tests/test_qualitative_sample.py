import pandas as pd
import pytest

from risk_escape.analysis.robustness import write_qualitative_sheet


def test_existing_qualitative_sample_is_not_overwritten(tmp_path):
    sample = tmp_path / "qualitative.csv"
    original = "pr_id,coder_a_label\n1,miss\n"
    sample.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError, match="preserve or move"):
        write_qualitative_sheet({}, pd.DataFrame(), {}, pd.DataFrame(), sample)

    assert sample.read_text(encoding="utf-8") == original

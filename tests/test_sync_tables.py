import importlib.util

import pytest

from risk_escape.config import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("sync_tables", PROJECT_ROOT / "scripts" / "sync_tables.py")
sync_tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync_tables)


def test_sync_replaces_only_labelled_generated_tables():
    generated = "\\begin{table}\n\\label{tab:a}\nNEW\n\\end{table}\n\\begin{table}\n\\label{tab:z}\nZ\n\\end{table}"
    manuscript = (
        "x\n\\begin{table}\n\\label{tab:a}\nOLD\n\\end{table}\n"
        "\\begin{table}\n\\label{tab:keep}\nKEEP\n\\end{table}\ny"
    )
    new, replaced = sync_tables.sync(manuscript, sync_tables.generated_blocks(generated))
    assert replaced == ["tab:a"]
    assert "NEW" in new and "OLD" not in new
    assert "KEEP" in new and "Z" not in new


def test_sync_inserts_missing_precision_before_ablation():
    precision = "\\begin{table}[htbp]\n\\label{tab:precision}\nPRECISION\n\\end{table}"
    ablation = "\\begin{table}\n\\label{tab:ablation}\nABLATION\n\\end{table}"
    new, replaced = sync_tables.sync(ablation, sync_tables.generated_blocks(precision))
    assert replaced == ["tab:precision"]
    assert new.index(precision) < new.index(ablation)


def test_sync_rejects_duplicate_labels():
    table = "\\begin{table}\n\\label{tab:a}\n\\end{table}"
    with pytest.raises(ValueError, match="Duplicate generated table label"):
        sync_tables.generated_blocks(table + table)
    with pytest.raises(ValueError, match="Duplicate manuscript table label"):
        sync_tables.sync(table + table, sync_tables.generated_blocks(table))


def test_sync_requires_anchor_for_missing_precision():
    precision = "\\begin{table}\n\\label{tab:precision}\n\\end{table}"
    with pytest.raises(ValueError, match="tab:ablation is missing"):
        sync_tables.sync("manuscript", sync_tables.generated_blocks(precision))

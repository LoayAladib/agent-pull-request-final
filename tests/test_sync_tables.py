import importlib.util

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

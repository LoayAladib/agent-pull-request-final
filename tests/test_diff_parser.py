"""Unit tests for unified diff parsing and comment hunk range extraction."""

from risk_escape.data.diff_parser import comment_hunk_new_range, parse_patch_hunks, parse_unified_diff


def test_parse_patch_hunks_line_numbers():
    patch = """@@ -10,4 +12,5 @@ def foo():
 context_before
-old_line
+new_line_1
+new_line_2
 context_after"""
    hunks = parse_patch_hunks(patch)
    assert len(hunks) == 1
    h = hunks[0]
    assert h.new_start == 12
    assert h.new_end == 16
    added = h.added_lines
    assert [(ln.new_lineno, ln.content) for ln in added] == [
        (13, "new_line_1"),
        (14, "new_line_2"),
    ]
    removed = h.removed_lines
    assert [(ln.old_lineno, ln.content) for ln in removed] == [(11, "old_line")]


def test_parse_unified_diff_multi_file():
    diff = """diff --git a/.env b/.env
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/.env
@@ -0,0 +1,2 @@
+API_KEY=secret1234567890
+DEBUG=false
diff --git a/requirements.txt b/requirements.txt
index 1111111..2222222 100644
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,2 +1,3 @@
 flask==2.3.0
+requests>=2.31.0
 pytest==8.0.0"""
    files = parse_unified_diff(diff)
    assert len(files) == 2
    assert files[0].filename == ".env"
    assert files[0].is_added_file
    assert files[1].filename == "requirements.txt"
    assert not files[1].is_added_file
    assert files[1].additions == 1


def test_comment_hunk_new_range():
    dh = """@@ -40,3 +42,4 @@
 line1
 line2
+added_line"""
    res = comment_hunk_new_range(dh)
    assert res == (42, 45, 44)

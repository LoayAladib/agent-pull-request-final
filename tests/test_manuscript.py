"""Verify the Elsevier IST manuscript is self-contained and matches generated tables."""

from __future__ import annotations

import re

import pytest

from risk_escape.config import FIGURES_DIR, GENERATED_DIR, RAW_RESULTS_DIR, TEX_DIR

MANUSCRIPT = TEX_DIR / "manuscript-ist.tex"
HIGHLIGHTS = TEX_DIR / "highlights.tex"
GENERATED_TABLES = GENERATED_DIR / "tables.tex"
SUMMARY_JSON = RAW_RESULTS_DIR / "summary.json"
FIGURES = ("forest_rq1", "escape_by_size", "persistence_km", "chance_localization", "framework_coverage", "study_overview", "takeaway_model")


@pytest.mark.skipif(not MANUSCRIPT.exists(), reason="IST manuscript not written yet")
def test_ist_manuscript_is_self_contained_and_clean():
    text = MANUSCRIPT.read_text(encoding="utf-8")
    assert "\\documentclass[review,12pt]{elsarticle}" in text
    assert "\\journal{Information and Software Technology}" in text
    assert "\\bibliographystyle{elsarticle-num}" in text
    assert "\\input{generated/" not in text
    assert "Marginal odds ratios for agent versus human PRs in the exact-matched sample" in text
    assert "These are not conditional paired odds ratios." in text
    assert "similarity range of 0.7--1.4 was chosen post hoc" in text
    assert "does not constitute a formal equivalence test" in text
    assert "parity" not in text.lower()
    assert "\\ph{" not in text
    assert "VERIFY" not in text
    assert "mint before final submission" not in text
    assert "manuscript injection" not in text

    for stem in FIGURES:
        assert (FIGURES_DIR / f"{stem}.png").exists(), f"missing results/figures/{stem}.png"
        assert f"../results/figures/{stem}.png" in text
        assert f"figures/{stem}.pdf" not in text

    # Ensure no '(retained)' label appears on RC5 or excluded indicators
    assert "RC5---Insecure code patterns (retained)" not in text
    assert "RC1 --- Dependency and supply chain (retained)" not in text or ("D4 &" not in text.split("\\label{tab:rc1}")[1].split("\\end{table}")[0])


def test_figures_are_not_copied_to_tex(tmp_path, monkeypatch):
    from risk_escape.reporting import figures

    tex_dir = tmp_path / "tex"
    monkeypatch.setattr(figures, "TEX_DIR", tex_dir, raising=False)
    paths = figures.plot_framework_coverage(tmp_path / "results" / "figures")
    assert paths == [tmp_path / "results" / "figures" / "framework_coverage.png"]
    assert paths[0].is_file()
    assert not tex_dir.exists()


def test_forest_plot_labels_range_as_similarity(tmp_path, monkeypatch):
    from risk_escape.reporting import figures

    def check_legend(fig, out_dir, stem):
        labels = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
        assert "Similarity range (0.7–1.4)" in labels
        figures.plt.close(fig)
        return []

    monkeypatch.setattr(figures, "_save", check_legend)
    figures.plot_forest_rq1(
        {"n_matched_pairs": 10, "indicator_rows": [{"id": "D1", "name": "Dependency", "agent_count": 3, "human_count": 4}]},
        tmp_path,
    )


@pytest.mark.parametrize("plot_name", ["plot_framework_coverage", "plot_study_overview", "plot_takeaway_model"])
def test_schematic_labels_fit_their_boxes(tmp_path, monkeypatch, plot_name):
    from risk_escape.reporting import figures

    original_box = figures._schematic_box
    boxes = []

    def record_box(ax, *args, **kwargs):
        original_box(ax, *args, **kwargs)
        boxes.append((ax.patches[-1], ax.texts[-1]))

    def check_layout(fig, out_dir, stem):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for patch, label in boxes:
            box = patch.get_window_extent(renderer)
            text = label.get_window_extent(renderer)
            assert box.x0 < text.x0 < text.x1 < box.x1, label.get_text()
            assert box.y0 < text.y0 < text.y1 < box.y1, label.get_text()
        figures.plt.close(fig)
        return []

    monkeypatch.setattr(figures, "_schematic_box", record_box)
    monkeypatch.setattr(figures, "_save", check_layout)
    getattr(figures, plot_name)(tmp_path)
    assert boxes


def test_chance_plot_aligns_coincident_markers_and_legend(tmp_path, monkeypatch):
    from risk_escape.reporting import figures

    rows = [
        {"key": f"D{i}", "instances": 10, "observed_localized_pct": 20, "chance_localized_pct": 20}
        for i in range(1, 4)
    ]
    overall = {"observed_rer_pct": 50, "observed_rer_ci": [40, 60], "chance_rer_pct": 50, "n_prs": 10}

    def check_layout(fig, out_dir, stem):
        fig.canvas.draw()
        ax = fig.axes[0]
        chance, observed, chance_outline = ax.collections[:3]
        chance_xy = ax.transData.transform(chance.get_offsets())
        observed_xy = ax.transData.transform(observed.get_offsets())
        assert all(chance_xy[:, 1] == observed_xy[:, 1])
        assert chance.get_sizes()[0] == observed.get_sizes()[0] == chance_outline.get_sizes()[0]
        assert chance.get_zorder() < observed.get_zorder() < chance_outline.get_zorder()
        assert (chance.get_offsets() == chance_outline.get_offsets()).all()
        assert all(line.get_ydata()[0] == line.get_ydata()[1] for line in ax.lines)
        legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
        assert all(y < legend.y0 for y in chance_xy[:, 1])
        figures.plt.close(fig)
        return []

    monkeypatch.setattr(figures, "_save", check_layout)
    figures.plot_chance_localization({"instance_rows": rows, "overall": overall}, None, tmp_path)


@pytest.mark.skipif(not HIGHLIGHTS.exists(), reason="highlights file not written yet")
def test_highlights_meet_elsevier_85_char_limit():
    bullets = [ln.strip()[len("\\item "):] for ln in HIGHLIGHTS.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("\\item ")]
    assert 3 <= len(bullets) <= 5, f"Elsevier expects 3-5 highlights, got {len(bullets)}"
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"


@pytest.mark.skipif(not (MANUSCRIPT.exists() and GENERATED_TABLES.exists()), reason="no generated tables yet")
def test_manuscript_contains_generated_tables_verbatim():
    text = MANUSCRIPT.read_text(encoding="utf-8")
    generated = GENERATED_TABLES.read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", generated, flags=re.DOTALL)
    kept = [
        t
        for t in tables
        if (m := re.search(r"\\label\{(tab:[^}]+)\}", t)) and m.group(1) in text
    ]
    assert len(kept) >= 8, f"Expected >= 8 generated tables in manuscript, found {len(kept)}"
    missing = []
    for table in kept:
        for line in table.splitlines():
            s = line.strip()
            if s and not s.startswith("%") and s not in text:
                missing.append(s)
    assert not missing, f"IST manuscript out of date with {GENERATED_TABLES}: {missing[:5]}"

"""Generate publication-quality figures for RQ1, RQ3, RQ4, and sensitivity analyses."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from risk_escape.analysis.escape import wilson_ci
from risk_escape.config import TEX_DIR

# One visual style for every figure (Elsevier / IST print): primary in BLUE, reference in GREY,
# open axes, 300 dpi PNG, sans-serif type sized for full-width (~7.5 in) embedding.
BLUE = "#1f4e79"
BLUE_LIGHT = "#4a7bb0"
BLUE_TINT = "#dae4f0"
GREY = "#404040"
GREY_MID = "#737373"
GREY_LIGHT = "#c4c4c4"
INK = "#1a1a1a"
LINE_W = 1.35
TITLE_SIZE = 10.5
LABEL_SIZE = 9.5
TICK_SIZE = 9
LEGEND_SIZE = 8.5
FIG_DPI = 300
TEXT_WIDTH_IN = 7.48
SCHEMATIC_FONT_BODY = 9.0
SCHEMATIC_FONT_TITLE = 10.5
SCHEMATIC_FONT_NOTE = 8.0
SCHEMATIC_FACE = "#f6f7f9"
SCHEMATIC_FACE_EMPHASIS = BLUE_TINT
SCHEMATIC_FACE_STAGE = "#eceff3"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": TICK_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.85,
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "grid.color": GREY_LIGHT,
        "legend.fontsize": LEGEND_SIZE,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "savefig.dpi": FIG_DPI,
        "figure.dpi": 100,
    }
)


def _style_axes(ax: plt.Axes, *, grid_axis: str | None = "y") -> None:
    ax.tick_params(axis="both", which="major", width=0.85, length=3.5, labelsize=TICK_SIZE)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GREY_MID)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle=":", alpha=0.45, color=GREY_LIGHT, linewidth=0.7)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_fig_dir = TEX_DIR / "figures"
    tex_fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    # PNG only: the manuscript embeds PNG figures at 300 dpi (IST/Elsevier minimum).
    p = out_dir / f"{stem}.png"
    fig.savefig(p, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.06)
    p_tex = tex_fig_dir / f"{stem}.png"
    fig.savefig(p_tex, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.06)
    paths.append(p)
    plt.close(fig)
    return paths


def plot_forest_rq1(cem_result: dict, out_dir: Path) -> list[Path]:
    """Forest plot of matched agent-vs-human odds ratios with 95% exact/Haldane CIs."""
    rows = cem_result["indicator_rows"]
    if not rows:
        return []

    labels = [f"{r['id']}: {r['name']}" for r in rows]
    n_pairs = max(1, cem_result["n_matched_pairs"])
    ors, lo_errs, hi_errs = [], [], []
    for r in rows:
        a_y = r["agent_count"] + 0.5
        a_n = (n_pairs - r["agent_count"]) + 0.5
        h_y = r["human_count"] + 0.5
        h_n = (n_pairs - r["human_count"]) + 0.5
        or_val = (a_y * h_n) / (a_n * h_y)
        se = np.sqrt(1 / a_y + 1 / a_n + 1 / h_y + 1 / h_n)
        lo = float(np.exp(np.log(or_val) - 1.96 * se))
        hi = float(np.exp(np.log(or_val) + 1.96 * se))
        ors.append(or_val)
        lo_errs.append(max(0.0, or_val - lo))
        hi_errs.append(max(0.0, hi - or_val))

    y_pos = np.arange(len(rows))[::-1]
    fig_h = max(4.2, 0.38 * len(rows) + 1.6)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.92, fig_h))
    ax.axvspan(0.7, 1.4, color=GREY_LIGHT, alpha=0.22, zorder=0, label="Parity band (0.7–1.4)")
    ax.axvline(1.0, color=GREY, linestyle="--", linewidth=1.0, label="OR = 1")
    ax.errorbar(
        ors,
        y_pos,
        xerr=[lo_errs, hi_errs],
        fmt="o",
        color=BLUE,
        ecolor=BLUE,
        elinewidth=LINE_W,
        capsize=3.5,
        capthick=0.9,
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=1.2,
        markeredgecolor=BLUE,
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=TICK_SIZE)
    ax.set_xlabel("Matched odds ratio, agent vs. human (log scale)")
    _style_axes(ax, grid_axis="x")
    ax.legend(loc="lower right", fontsize=LEGEND_SIZE)
    fig.tight_layout()
    return _save(fig, out_dir, "forest_rq1")


def plot_escape_by_size(escape_cohort_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot PR-level Review Escape Rate across changed-LOC buckets with Wilson 95% CIs."""
    buckets = ["1-10", "11-50", "51-200", "201-1000", ">1000"]
    rates, lo_errs, hi_errs, ns = [], [], [], []
    for b in buckets:
        sub = escape_cohort_df[escape_cohort_df["loc_bucket"] == b]
        n = len(sub)
        k = int(sub["escaped"].sum()) if n else 0
        pct, lo, hi = wilson_ci(k, n)
        rates.append(pct)
        lo_errs.append(max(0.0, pct - lo))
        hi_errs.append(max(0.0, hi - pct))
        ns.append(n)

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN * 0.92, 4.0))
    x = np.arange(len(buckets))
    bars = ax.bar(x, rates, color=BLUE, width=0.58, edgecolor=INK, linewidth=0.6, zorder=2)
    ax.errorbar(x, rates, yerr=[lo_errs, hi_errs], fmt="none", ecolor=INK, capsize=4, linewidth=LINE_W, zorder=3)
    for bar, r, hi_e, n in zip(bars, rates, hi_errs, ns):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(104.0, r + hi_e + 2.5),
            f"{r:.1f}%\n(n={n})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b} LOC" for b in buckets], fontsize=TICK_SIZE)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Review escape rate (%)")
    _style_axes(ax, grid_axis="y")
    fig.tight_layout()
    return _save(fig, out_dir, "escape_by_size")


def plot_persistence_km(events_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot Kaplan-Meier survival curves for post-merge persistence by category and review attention."""
    has_attention = "review_status" in events_df.columns and events_df["review_status"].nunique() > 1
    if has_attention:
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 4.1), sharey=True, constrained_layout=True)
        ax_cat, ax_att = axes
    else:
        fig, ax_cat = plt.subplots(figsize=(7.2, 4.2))
        ax_att = None

    palette = {"RC1": BLUE, "RC2": "#b73c2b", "RC3": "#1d7a5c", "RC4": "#6b4c9a"}
    line_styles = {"RC1": "-", "RC2": "--", "RC3": "-.", "RC4": ":"}

    def _draw_km(ax: plt.Axes, sub: pd.DataFrame, color: str, label: str, ls: str = "-") -> None:
        times = sorted(set(sub["duration_days"].tolist()))
        n_at_risk = len(sub)
        surv = 1.0
        xs, ys = [0], [100.0]
        for t in times:
            at_t = sub[sub["duration_days"] == t]
            d = int(at_t["event_removed"].sum())
            c = int((1 - at_t["event_removed"]).sum())
            if n_at_risk > 0 and d > 0:
                surv *= 1.0 - (d / n_at_risk)
            xs.append(int(t))
            ys.append(100.0 * surv)
            n_at_risk -= d + c
        ax.step(xs, ys, where="post", linewidth=LINE_W + 0.4, linestyle=ls, color=color, label=f"{label} (n={len(sub)})")

    cat_df = events_df[events_df["in_random_sample"].astype(bool)] if "in_random_sample" in events_df.columns else events_df
    for cat in ("RC1", "RC2", "RC3", "RC4"):
        sub = cat_df[cat_df["category"] == cat]
        if not sub.empty:
            _draw_km(ax_cat, sub, palette.get(cat, GREY), cat, ls=line_styles.get(cat, "-"))

    x_max = 380
    ax_cat.set_xlim(0, x_max)
    ax_cat.set_ylim(0, 105)
    ax_cat.set_xlabel("Days since merge (right-censored at 2026-11-30)")
    ax_cat.set_ylabel("Indicators surviving on default branch (%)")
    ax_cat.set_title("(a) By risk category (random sample)", fontweight="bold", pad=8)
    ax_cat.legend(loc="lower left", handlelength=2.4)
    _style_axes(ax_cat, grid_axis="both")
    for d in (30, 90, 180, 365):
        ax_cat.axvline(d, color=GREY_LIGHT, linewidth=0.7, zorder=0)

    if ax_att is not None:
        att_styles = [
            ("localized", "#117864", "Localised review", "-"),
            ("escaped_reviewed", "#922b21", "Escaped (reviewed elsewhere)", "--"),
            ("unreviewed", GREY, "No inline comment", ":"),
        ]
        for key, col, lbl, ls in att_styles:
            sub = events_df[events_df["review_status"] == key]
            if not sub.empty:
                _draw_km(ax_att, sub, col, lbl, ls=ls)
        ax_att.set_xlim(0, x_max)
        ax_att.set_xlabel("Days since merge (right-censored at 2026-11-30)")
        ax_att.set_title("(b) By review status (random sample + supplement)", fontweight="bold", pad=8)
        ax_att.legend(loc="lower left", handlelength=2.4)
        _style_axes(ax_att, grid_axis="both")

    if not has_attention:
        fig.tight_layout()
    return _save(fig, out_dir, "persistence_km")


def plot_chance_localization(chance_agent: dict, chance_human: dict | None, out_dir: Path) -> list[Path]:
    """Observed vs. chance-expected localization per indicator, plus PR-level escape for both arms."""
    rows = [r for r in chance_agent.get("instance_rows", []) if not r["key"].startswith("RC") and r["instances"] > 0]
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: r["observed_localized_pct"])
    fig_h = max(4.2, 0.34 * len(rows) + 1.8)
    fig, (ax_i, ax_p) = plt.subplots(
        1,
        2,
        figsize=(TEXT_WIDTH_IN, fig_h),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28},
        constrained_layout=True,
    )
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        ax_i.plot([r["chance_localized_pct"], r["observed_localized_pct"]], [yi, yi], color=GREY_LIGHT, linewidth=LINE_W, zorder=1)
    ax_i.scatter([r["chance_localized_pct"] for r in rows], y, marker="o", facecolors="white", edgecolors=GREY, s=42, zorder=2, label="Chance (random comment placement)")
    ax_i.scatter([r["observed_localized_pct"] for r in rows], y, marker="o", color=BLUE, s=42, zorder=3, label="Observed")
    ax_i.set_yticks(y)
    ax_i.set_yticklabels([f"{r['key']} (n={r['instances']:,})" for r in rows], fontsize=LEGEND_SIZE)
    ax_i.set_xlabel("Instances with a localised comment (%)")
    ax_i.set_title("(a) Instance-level localisation, agent PRs", fontweight="bold", pad=8)
    _style_axes(ax_i, grid_axis="x")
    ax_i.legend(loc="upper left")

    arms = [("Agent", chance_agent.get("overall", {}))]
    if chance_human and chance_human.get("overall"):
        arms.append(("Human", chance_human["overall"]))
    x = np.arange(len(arms))
    w = 0.36
    obs = [a[1]["observed_rer_pct"] for a in arms]
    obs_err = [[a[1]["observed_rer_pct"] - a[1]["observed_rer_ci"][0] for a in arms], [a[1]["observed_rer_ci"][1] - a[1]["observed_rer_pct"] for a in arms]]
    exp = [a[1]["chance_rer_pct"] for a in arms]
    exp_err = [[a[1]["chance_rer_pct"] - a[1].get("chance_rer_95_interval", [a[1]["chance_rer_pct"]] * 2)[0] for a in arms], [a[1].get("chance_rer_95_interval", [a[1]["chance_rer_pct"]] * 2)[1] - a[1]["chance_rer_pct"] for a in arms]]
    ax_p.bar(
        x - w / 2,
        obs,
        w,
        color=BLUE,
        edgecolor=INK,
        linewidth=0.55,
        yerr=obs_err,
        capsize=3,
        error_kw={"ecolor": INK, "linewidth": LINE_W},
        label="Observed",
        zorder=2,
    )
    ax_p.bar(
        x + w / 2,
        exp,
        w,
        color="white",
        edgecolor=GREY_MID,
        hatch="///",
        linewidth=0.85,
        yerr=exp_err,
        capsize=3,
        error_kw={"ecolor": INK, "linewidth": LINE_W},
        label="Chance",
        zorder=2,
    )
    ax_p.set_xticks(x)
    ax_p.set_xticklabels([f"{a[0]} (n={a[1]['n_prs']:,})" for a in arms], fontsize=TICK_SIZE)
    ax_p.set_ylim(0, 100)
    ax_p.set_ylabel("Risky reviewed PRs escaping review (%)")
    ax_p.set_title("(b) PR-level review escape", fontweight="bold", pad=8)
    _style_axes(ax_p, grid_axis="y")
    ax_p.legend(loc="upper right", ncol=1)
    return _save(fig, out_dir, "chance_localization")


def _schematic_canvas(fig_w: float = TEXT_WIDTH_IN, fig_h: float = 3.25) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _schematic_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    face: str = SCHEMATIC_FACE,
    edge: str = GREY_MID,
    lw: float = 1.0,
    fontsize: float = SCHEMATIC_FONT_BODY,
    weight: str | None = None,
    emphasis: bool = False,
) -> None:
    from matplotlib.patches import FancyBboxPatch

    if emphasis:
        face = SCHEMATIC_FACE_EMPHASIS
        edge = BLUE
        lw = max(lw, 1.55)
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=1.8",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        transform=ax.transData,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        weight=weight,
        color=INK,
        linespacing=1.22,
        zorder=3,
    )


def _schematic_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    style: str = "simple",
) -> None:
    from matplotlib.patches import FancyArrowPatch

    kwargs: dict[str, object] = {
        "arrowstyle": "-|>",
        "mutation_scale": 11,
        "linewidth": 1.05,
        "color": GREY,
        "zorder": 1,
    }
    if style == "elbow":
        kwargs["connectionstyle"] = "angle,angleA=0,angleB=90,rad=0"
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), **kwargs))


def _schematic_h_arrow(ax: plt.Axes, x0: float, x1: float, y: float) -> None:
    _schematic_arrow(ax, x0, y, x1, y)


def _schematic_v_arrow(ax: plt.Axes, x: float, y0: float, y1: float) -> None:
    _schematic_arrow(ax, x, y0, x, y1)


def plot_framework_coverage(out_dir: Path) -> list[Path]:
    """Five-stage review coverage framework (Figure fig:framework)."""
    stages = [
        ("Agent PR adds a\nrisk-bearing hunk", "Risk introduction", "RQ1: adjusted OR for\nany indicator: 0.89"),
        ("Hunk is visible\nin the diff", "Visibility", "Controlled by the\nchance baseline"),
        ("Reviewer comment\nnear the hunk?", "Localisation", "RQ2: anchor-rule escape\n3.1 points above chance"),
        ("No nearby comment:\nPR escapes and\nmerges", "Escape", "RQ3: 57.1% of risky\nreviewed agent PRs"),
        ("Risk persists on the\ndefault branch", "Persistence", "RQ4: overall sample,\n59.1% after one year"),
    ]
    n = len(stages)
    gap = 3.2
    margin_x = 2.2
    usable = 100 - 2 * margin_x - (n - 1) * gap
    w = usable / n
    h = 22
    y_box = 44
    fig, ax = _schematic_canvas(TEXT_WIDTH_IN, 3.05)
    for i, (body, title, foot) in enumerate(stages):
        x = margin_x + i * (w + gap)
        _schematic_box(ax, x, y_box, w, h, body, emphasis=(i == 3))
        ax.text(
            x + w / 2,
            y_box + h + 2.8,
            title,
            ha="center",
            va="bottom",
            fontsize=SCHEMATIC_FONT_TITLE,
            weight="bold",
            color=INK,
        )
        ax.text(
            x + w / 2,
            y_box - 2.5,
            foot,
            ha="center",
            va="top",
            fontsize=SCHEMATIC_FONT_NOTE,
            color=GREY,
        )
        if i < n - 1:
            _schematic_h_arrow(ax, x + w + 0.6, x + w + gap - 0.6, y_box + h / 2)
    fig.tight_layout(pad=0.35)
    return _save(fig, out_dir, "framework_coverage")


def plot_study_overview(out_dir: Path) -> list[Path]:
    """Pipeline and RQ mapping (Figure fig:overview)."""
    fig, ax = _schematic_canvas(TEXT_WIDTH_IN, 3.65)
    _schematic_box(ax, 3, 62, 22, 14, "AIDev v4\ncurated agent PRs")
    _schematic_box(ax, 3, 44, 22, 14, "Same-repository merged\nhuman PRs (GitHub API)")
    _schematic_box(ax, 29, 74, 24, 12, "Pilot gate on 5,000 PRs\n(13 piloted \u2192 10)")
    _schematic_box(
        ax,
        29,
        48,
        24,
        18,
        "Diff parsing and\n10 frozen risk indicators\n(RC1--RC4)",
        face=SCHEMATIC_FACE_STAGE,
        lw=1.15,
    )
    _schematic_box(ax, 29, 28, 24, 14, "Codebook audit and\nheld-out blinded sample")
    rq_boxes = [
        (72, 72, "RQ1 Prevalence\nCEM and within-\nrepository model"),
        (72, 56, "RQ2 Localisation\nvs. chance baseline"),
        (72, 40, "RQ3 Escape\ncorrelates"),
        (72, 24, "RQ4 Persistence\nKaplan-Meier on clones"),
    ]
    for x, y, txt in rq_boxes:
        _schematic_box(ax, x, y, 25, 12.5, txt, face=SCHEMATIC_FACE_STAGE, weight="bold", fontsize=8.8)
    detect_mid_x = 29 + 12
    detect_right = 29 + 24
    _schematic_arrow(ax, 25, 69, 29, 69, style="elbow")
    _schematic_arrow(ax, 25, 51, 29, 55, style="elbow")
    _schematic_v_arrow(ax, detect_mid_x, 74, 66)
    _schematic_v_arrow(ax, detect_mid_x, 48, 44)
    _schematic_v_arrow(ax, detect_mid_x, 28, 24)
    for y in (78, 62, 46, 30):
        _schematic_h_arrow(ax, detect_right, 72, y)
    fig.tight_layout(pad=0.35)
    return _save(fig, out_dir, "study_overview")


def plot_takeaway_model(out_dir: Path) -> list[Path]:
    """Implications path model (Figure fig:takeaway)."""
    n = 5
    gap = 2.6
    margin_x = 1.5
    usable = 100 - 2 * margin_x - (n - 1) * gap
    w = usable / n
    h_top = 24
    h_bot = 20
    y_top = 58
    y_bot = 22
    stages = [
        "Agent PR\nwith a risk\nindicator",
        "Risk indicator\nvisible in\nthe patch",
        "Review escape\n57.1% of risky\nreviewed agent PRs",
        "Overall sample\n59.1% remain\nafter one year",
        "Recommended\nmitigation",
    ]
    mitigations = [
        "Risk highlighting\n(all indicators)",
        "SHA pinning\nenforcement (W3)",
        "Permission review\nprompts (W1)",
        "Suppression-warning\nreview gates\n(C1, C2)",
        "Review assignment for\ndependency changes\n(D1-D3, D7)",
    ]
    fig, ax = _schematic_canvas(TEXT_WIDTH_IN, 3.75)
    for i in range(n):
        x = margin_x + i * (w + gap)
        _schematic_box(
            ax,
            x,
            y_top,
            w,
            h_top,
            stages[i],
            emphasis=(i == 2),
            weight="bold" if i in (2, 4) else None,
        )
        _schematic_box(ax, x, y_bot, w, h_bot, mitigations[i], face="white", fontsize=8.5)
        if i < n - 1:
            _schematic_h_arrow(ax, x + w + 0.45, x + w + gap - 0.45, y_top + h_top / 2)
    from matplotlib.patches import FancyBboxPatch

    pad = 1.8
    fit = FancyBboxPatch(
        (margin_x - pad, y_bot - pad),
        100 - 2 * margin_x + 2 * pad,
        h_bot + 2 * pad,
        boxstyle="round,pad=0.012,rounding_size=1.5",
        linewidth=1.0,
        edgecolor=GREY_MID,
        facecolor="none",
        linestyle=(0, (4, 3)),
        zorder=1,
    )
    ax.add_patch(fit)
    ax.text(
        50,
        y_bot - 6,
        "Proposed interventions, not evaluated",
        ha="center",
        va="top",
        fontsize=SCHEMATIC_FONT_NOTE,
        color=GREY,
        style="italic",
    )
    last_x = margin_x + 4 * (w + gap) + w / 2
    _schematic_v_arrow(ax, last_x, y_top, y_bot + h_bot)
    fig.tight_layout(pad=0.35)
    return _save(fig, out_dir, "takeaway_model")


def plot_manuscript_schematics(out_dir: Path | None = None) -> list[Path]:
    """Static manuscript schematics (PNG only; no summary.json required)."""
    target = out_dir or (TEX_DIR / "figures")
    paths: list[Path] = []
    paths += plot_framework_coverage(target)
    paths += plot_study_overview(target)
    paths += plot_takeaway_model(target)
    return paths

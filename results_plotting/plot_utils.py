#!/usr/bin/env python3
"""Shared plotting helpers and figure builders used by the results_plotting scripts."""

import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, precision_recall_curve
from statsmodels.stats.multitest import multipletests

CUSTOM_PALETTE = [
    "#4B82BF",  # blue
    "#D75B8A",  # rose (replaces harsh red)
    "#855EC0",  # purple
    "#53B59E",  # teal-green
    "#EAA31D",  # gold (replaces bright yellow)
    "#F27A40",  # terracotta (replaces bright orange)
    "#C68BCF",  # lavender-pink
]
SEABORN_COLORS = sns.color_palette(CUSTOM_PALETTE)

TITLE_SIZE = 17
LABEL_SIZE = 15
TICK_SIZE = 12
LEGEND_SIZE = 11

PREFERRED_TARGET_ORDER = ["MetaTemporal", "MesialTemporal", "TemporoParietal", "Frontal"]


# ------------------------------
# Formatting helpers
# ------------------------------
FIGURE_SET_LABEL = ""  # data set named in figure titles ("held-out test" / "AVID"); set once per script


def set_figure_set(out_dir, dataset: str) -> str:
    """Name the data set for figure titles from where the figures go: <run>/validation/figures_<set> = external set."""
    global FIGURE_SET_LABEL
    FIGURE_SET_LABEL = external_name(dataset) if "validation" in Path(out_dir).parts else "held-out test"
    return FIGURE_SET_LABEL


def with_set(title: str) -> str:
    """Figure title plus the data set, e.g. "Calibration, held-out test"."""
    return f"{title}, {FIGURE_SET_LABEL}" if FIGURE_SET_LABEL else title


def external_name(ext_dataset: str) -> str:
    """Display name of an external set from its run_val.py dataset name: AVID_unseen -> AVID, OASIS_unseen -> OASIS."""
    return ext_dataset.removesuffix("_unseen")


def combine_dx_groups(s: pd.Series) -> pd.Series:
    """CU / MCI / AlzCS dem kept as is; every other diagnosis (e.g. DLB, FTD) -> "Other".
    A missing diagnosis stays missing rather than being counted as "Other"."""
    s = s.astype("string")
    s_norm = s.str.strip().str.lower()
    dx_map = {
        "cu": "CU",
        "mci": "MCI",
        "alzcs dem": "AlzCS dem",
    }
    out = s_norm.map(dx_map).fillna("Other").astype("string")
    out[s.isna()] = pd.NA
    return out


def fdr_bh(p_values: pd.Series) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (statsmodels), aligned with the input (NaN in -> NaN out).

    NaN inputs are excluded from the correction rather than carried through it: a test that could
    not be run (a subgroup with one level, an empty contingency column) must not change the
    adjustment for the tests that did run.
    """
    p_all = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p_all), np.nan, dtype=float)
    valid = np.isfinite(p_all)
    if valid.any():
        out[valid] = multipletests(p_all[valid], method="fdr_bh")[1]
    return out


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a proportion, as a (low, high) pair on the 0-1 scale.

    Preferred over the normal approximation for the small groups this analysis keeps running
    into (a site can contribute single-digit visual-read positives): it stays inside [0, 1]
    and is still sensible at k = 0 or k = n, where the Wald interval collapses to zero width.
    """
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """AUC with a percentile bootstrap 95% CI, as (auc, low, high).

    Bootstrap rather than DeLong for consistency with the kappa CIs in
    plot_discordant_findings.py - one resampling convention across the repo, and at these group
    sizes the two agree to about the second decimal anyway. Returns NaNs when a group has only
    one class present, where AUC is undefined (common for a small site's read-positive count).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return (np.nan, np.nan, np.nan)
    auc = roc_auc_score(y_true, y_prob)
    rng = np.random.default_rng(seed)
    boot = []
    for idx in rng.integers(0, len(y_true), size=(n_boot, len(y_true))):
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not boot:
        return (auc, np.nan, np.nan)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (float(auc), float(lo), float(hi))


def get_display_order(values: pd.Series, col: str):
    present = set(values.astype("string").fillna("NA"))
    preferred_orders = {
        "dx_grouped": ["CU", "MCI", "AlzCS dem", "Other"],
        "gender": ["1", "2", "NA"],
        "amyloid_status": ["0.0", "1.0", "NA", "0", "1"],
        "apoe": ["0.0", "1.0", "NA", "0", "1"],
    }

    if col in preferred_orders:
        order = [x for x in preferred_orders[col] if x in present]
        remaining = [x for x in values.value_counts().index if x not in order]
        return order + remaining

    return list(values.value_counts().index)


def get_category_palette(order):
    palette = {}
    for i, value in enumerate(order):
        palette[value] = CUSTOM_PALETTE[i % len(CUSTOM_PALETTE)]
    return palette


def pretty_region_name(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))


def format_suvr_label(display_target=None) -> str:
    if display_target:
        return f"{display_target} SUVR"
    return "SUVR"




def order_targets(targets: list[str]) -> list[str]:
    target_map = {t.lower(): t for t in targets}
    ordered = []
    for pref in PREFERRED_TARGET_ORDER:
        key = pref.lower()
        if key in target_map:
            ordered.append(target_map[key])
    remaining = [t for t in targets if t not in ordered]
    return ordered + remaining


def infer_targets(df_preds: pd.DataFrame) -> list[str]:
    targets = []
    for col in df_preds.columns:
        if col.endswith("_y"):
            target = col[:-2]
            pred_col = f"{target}_pred"
            if pred_col in df_preds.columns:
                targets.append(target)
    return targets


def get_valid_target_values(df: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    y_true = pd.to_numeric(df[f"{target}_y"], errors="coerce").to_numpy()
    y_pred = pd.to_numeric(df[f"{target}_pred"], errors="coerce").to_numpy()
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[valid], y_pred[valid]


def get_plot_limits(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    lo = float(np.nanmin([y_true.min(), y_pred.min()]))
    hi = float(np.nanmax([y_true.max(), y_pred.max()]))
    return lo, hi


def compute_regression_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "pearson_r": np.nan, "bias": np.nan}

    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    bias = float(np.mean(error))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if n > 1 else np.nan

    return {"n": n, "mae": mae, "rmse": rmse, "r2": r2, "pearson_r": pearson_r, "bias": bias}


def compute_region_stats_table(df_preds_wide: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    rows = []
    for target in order_targets(targets):
        y_true, y_pred = get_valid_target_values(df_preds_wide, target)
        rows.append({"target": target, **compute_regression_stats(y_true, y_pred)})
    return pd.DataFrame(rows)


def find_demo_csv() -> Path | None:
    script_path = Path(__file__).resolve()
    demo_candidates = [
        script_path.parents[1] / "data" / "demo.csv",
        script_path.parents[2] / "data" / "demo.csv",
    ]
    return next((p for p in demo_candidates if p.exists()), None)


def resolve_path(path_value: str | None, fallback_fn) -> Path | None:
    """A CLI-supplied path wins; otherwise fall back to auto-detection (e.g. find_demo_csv).
    Used for demographics CSVs that don't live at the default data/demo.csv (e.g. a
    dataset-specific file like demo_test_subset_tau_raw.csv on the cluster)."""
    if path_value:
        return Path(path_value).expanduser().resolve()
    return fallback_fn()


def resolve_existing_path(candidates, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {label}. Checked:\n{searched}")


# ------------------------------
# Figure scaffolding helpers
# ------------------------------
def finalize_figure(fig, *, rect=(0.0, 0.0, 0.97, 0.97)):
    fig.tight_layout(rect=rect)


def save_figure(fig, out_path: Path, **kwargs) -> bool:
    fig.savefig(out_path, **kwargs)
    return True


def style_axes(ax, title: str, xlabel: str, ylabel: str, *, xrotation: int = 0):
    # wrap=True measures the title against the actual figure width at render time (unlike a
    # fixed character-count wrap), so it only wraps when the title would actually overflow.
    ax.set_title(str(title), fontsize=TITLE_SIZE, pad=12, loc="center", wrap=True)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(axis="x", rotation=xrotation, labelsize=TICK_SIZE)
    ax.tick_params(axis="y", labelsize=TICK_SIZE)
    ax.grid(alpha=0.28)


def style_legend(ax, *, boxed: bool = True, **kwargs):
    """Draws a rounded-corner frame around the legend (fancybox) with a translucent white
    background by default, for every chart's legend - boxed=False opts back out to a
    frameless legend for a specific panel if one ever needs it."""
    if boxed:
        legend = ax.legend(fontsize=LEGEND_SIZE, frameon=True, fancybox=True,
                            framealpha=0.9, edgecolor="0.75", **kwargs)
    else:
        legend = ax.legend(fontsize=LEGEND_SIZE, frameon=False, **kwargs)
    if legend is not None and legend.get_title() is not None:
        legend.get_title().set_fontsize(LEGEND_SIZE)
    return legend


def _add_legend_avoidance_proxies(ax, bin_labels, pct_of_scans):
    """Invisible placeholder bars added to `ax` (not ax2) mirroring the shape of the
    background histogram, scaled into ax's own y-limits. loc="best" only avoids overlapping
    artists that live on the same Axes it's attached to - it has no visibility into a twinx
    sibling's bars, so without this a "best"-placed legend can still land on top of a tall
    histogram bar. Call this after ax's ylim is finalized and before style_legend()."""
    y0, y1 = ax.get_ylim()
    max_pct = pct_of_scans.max()
    if max_pct <= 0:
        return
    frac = pct_of_scans.to_numpy() / max_pct
    for i, f in enumerate(frac):
        ax.add_patch(Rectangle((i - 0.325, y0), 0.65, f * (y1 - y0), alpha=0, zorder=-100))


def _draw_checkmark(fig, cx: float, cy: float, size_x: float = 0.0055, size_y: float = 0.012, color: str = "#2E8B45"):
    """A hand-drawn checkmark (two line segments) instead of a text glyph - sidesteps font
    fallback entirely (no risk of a missing-glyph box) and, being an actual line like
    everything else on these charts, looks native rather than like a dropped-in symbol.
    Short down-stroke then a longer up-stroke, the standard checkmark proportions.
    size_x/size_y are independent because figure-fraction x/y units aren't physically equal
    on a wide (width > height) figure - a symmetric size_x==size_y renders visibly flat
    ("vertically squished"); size_y needs to be noticeably larger to look upright. Added via
    fig.add_artist (a figure-level artist), not ax.plot - an Axes' own children are drawn
    during that Axes' render pass, which happens before the figure's own artists (like the
    table's background box), so an ax.plot line positioned here would end up painted over by
    that box even though it's visually "in front" by zorder within the axes alone."""
    fig.add_artist(Line2D(
        [cx - size_x, cx - size_x * 0.25, cx + size_x * 1.2],
        [cy, cy - size_y * 0.9, cy + size_y],
        transform=fig.transFigure, color=color, linewidth=2.0,
        solid_capstyle="round", solid_joinstyle="round", zorder=11, clip_on=False,
    ))


def _draw_cutoff_agreement_table(ax, value_col_label: str):
    """Compact checkmark table replacing the 3-line text legend on the cutoff-agreement
    charts: one row per line - a short line+marker swatch matching its actual plotted style,
    not a text label - columns for the three things being compared (Model / the quantitative
    value / Human visual read), with a checkmark under the two columns each line actually
    compares, and grey divider lines ruling off each row so it reads as a table. Positioned
    in figure coordinates, entirely outside the axes (in the right margin the caller reserves
    via finalize_figure's rect) rather than inside the plot, so it never sits on top of a
    line or the background histogram. value_col_label should be a short column header
    ("CL", "SUVR"), not the full region-specific value_label used in the chart title/axis -
    the table has no room for a long label and doesn't need it, since the region is already
    named in the title."""
    fig = ax.figure
    rows = [
        (CUSTOM_PALETTE[5], (True, True, False)),   # Model agrees with quantitative cutoff
        (CUSTOM_PALETTE[1], (False, True, True)),   # Human agrees with quantitative cutoff
        (CUSTOM_PALETTE[3], (True, False, True)),   # Model agrees with human
    ]
    col_labels = ["Model", value_col_label, "Human"]

    # Sized in physical inches, not figure-fraction - these panels use two different figure
    # widths (10" and 12"), and text has a fixed point size regardless, so a fixed *fraction*
    # of the figure is a different number of inches on each one (too narrow on the 10" one,
    # which is what caused the column headers to collide there).
    fig_w_in, fig_h_in = fig.get_size_inches()
    box_w_in, box_h_in = 2.3, 1.85
    margin_right_in = 0.08
    box_w, box_h = box_w_in / fig_w_in, box_h_in / fig_h_in
    box_x0 = 1.0 - (margin_right_in + box_w_in) / fig_w_in
    box_y0 = 0.5 - box_h / 2

    fig.add_artist(FancyBboxPatch(
        (box_x0, box_y0), box_w, box_h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure, facecolor="white", edgecolor="0.75",
        linewidth=1.0, zorder=10, clip_on=False,
    ))

    # 5 vertical slots (title, header, 3 data rows) sized off the content area, not the
    # full box - top_margin/bottom_margin keep the content from crowding the box edges.
    top_margin = 0.06 * box_h
    bottom_margin = 0.10 * box_h
    content_top = box_y0 + box_h - top_margin
    slot_h = (box_h - top_margin - bottom_margin) / 5

    def slot_center(k):
        return content_top - slot_h * (k + 0.5)

    def slot_bottom(k):
        return content_top - slot_h * (k + 1)

    title_y = slot_center(0)
    header_y = slot_center(1)
    row_ys = [slot_center(2 + i) for i in range(3)]

    line_x0, line_x1 = box_x0 + 0.22 / fig_w_in, box_x0 + 0.48 / fig_w_in
    line_mid = (line_x0 + line_x1) / 2
    col_xs = [box_x0 + box_w * frac for frac in (0.40, 0.62, 0.84)]

    fig.text(box_x0 + box_w / 2, title_y, "Agreement between", transform=fig.transFigure,
             ha="center", va="center", fontsize=TICK_SIZE, fontweight="bold", zorder=11)
    for cx, label in zip(col_xs, col_labels):
        fig.text(cx, header_y, label, transform=fig.transFigure, ha="center", va="center",
                 fontsize=TICK_SIZE - 2, zorder=11)

    # Grey rules between header/row1, row1/row2, row2/row3 - not under the title, which
    # reads as a heading for the whole table rather than its own separated row.
    for k in range(1, 4):
        y = slot_bottom(k)
        fig.add_artist(Line2D(
            [box_x0 + 0.015, box_x0 + box_w - 0.015], [y, y], transform=fig.transFigure,
            color="0.8", linewidth=0.9, zorder=10, clip_on=False,
        ))

    for (color, flags), ry in zip(rows, row_ys):
        # A plain line with a single marker at its midpoint - the same handle style
        # matplotlib's own legend() draws for these lines everywhere else, rather than a
        # marker at each end.
        fig.add_artist(Line2D(
            [line_x0, line_x1], [ry, ry], transform=fig.transFigure, color=color,
            linewidth=2.2, zorder=11, clip_on=False,
        ))
        fig.add_artist(Line2D(
            [line_mid], [ry], transform=fig.transFigure, color=color, marker="o",
            markersize=5, linestyle="None", zorder=11, clip_on=False,
        ))
        for cx, flag in zip(col_xs, flags):
            if flag:
                _draw_checkmark(fig, cx, ry)


def add_panel_labels(axes, labels: list[str], *, xytext=(-14, 8), fontsize=14):
    flat_axes = [ax for row in axes for ax in row]
    for ax, label in zip(flat_axes, labels):
        ax.annotate(
            label,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=xytext,
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            clip_on=False,
        )


def hide_unused_axes(axes, start_idx: int, total_slots: int, n_cols: int):
    for idx in range(start_idx, total_slots):
        row_idx = idx // n_cols
        col_idx = idx % n_cols
        axes[row_idx][col_idx].set_visible(False)


# ------------------------------
# Figure builders
# ------------------------------
def make_true_vs_predicted_panel(
    df_preds_wide: pd.DataFrame,
    out_dir: Path,
    targets: list[str],
    title: str,
    filename: str,
    stats_csv_path: Path | None = None,
):
    targets = order_targets(targets)
    if not targets:
        return

    n_cols = 2 if len(targets) > 1 else 1
    n_rows = math.ceil(len(targets) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 5.2 * n_rows), squeeze=False)

    stats_rows = []
    for idx, target in enumerate(targets):
        r = idx // n_cols
        c = idx % n_cols
        ax = axes[r][c]

        y_true, y_pred = get_valid_target_values(df_preds_wide, target)
        if len(y_true) == 0:
            ax.set_visible(False)
            continue

        stats = compute_regression_stats(y_true, y_pred)
        stats_rows.append({"target": target, **stats})

        ax.scatter(
            y_true,
            y_pred,
            alpha=0.85,
            s=38,
            edgecolor="white",
            linewidth=0.45,
            color=SEABORN_COLORS[0],
        )
        lo, hi = get_plot_limits(y_true, y_pred)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray", linewidth=1.2, alpha=0.5)
        if len(y_true) > 1:
            fit_coeffs = np.polyfit(y_true, y_pred, 1)
            fit_fn = np.poly1d(fit_coeffs)
            ax.plot([lo, hi], fit_fn([lo, hi]), linestyle="-", color="black", linewidth=1.8)

        display_target = pretty_region_name(target)
        style_axes(
            ax,
            display_target,
            "Reference SUVR",
            "Predicted SUVR",
        )
        stats_text = (
            f"r = {stats['pearson_r']:.3f}\n"
            f"MAE = {stats['mae']:.3f}\n"
            f"RMSE = {stats['rmse']:.3f}\n"
            f"R² = {stats['r2']:.3f}"
        )
        ax.text(
            0.96,
            0.96,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=TICK_SIZE,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    hide_unused_axes(axes, len(targets), n_rows * n_cols, n_cols)
    add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(targets))])

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)

    if stats_csv_path is not None and stats_rows:
        pd.DataFrame(stats_rows).to_csv(stats_csv_path, index=False)


def make_bland_altman_panel(
    df_preds_wide: pd.DataFrame,
    out_dir: Path,
    targets: list[str],
    filename: str,
):
    """Mean-vs-difference agreement plot (Bland-Altman) per region."""
    targets = order_targets(targets)
    if not targets:
        return

    n_cols = 2 if len(targets) > 1 else 1
    n_rows = math.ceil(len(targets) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 5.2 * n_rows), squeeze=False)

    for idx, target in enumerate(targets):
        r = idx // n_cols
        c = idx % n_cols
        ax = axes[r][c]

        y_true, y_pred = get_valid_target_values(df_preds_wide, target)
        if len(y_true) == 0:
            ax.set_visible(False)
            continue

        mean_vals = (y_true + y_pred) / 2
        diff_vals = y_pred - y_true
        bias = float(np.mean(diff_vals))
        sd = float(np.std(diff_vals, ddof=1)) if len(diff_vals) > 1 else 0.0
        loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

        ax.scatter(mean_vals, diff_vals, alpha=0.85, s=38, edgecolor="white", linewidth=0.45, color=SEABORN_COLORS[0])
        ax.axhline(0, color="lightgray", linewidth=1.0)
        ax.axhline(bias, color="black", linewidth=1.6)
        ax.axhline(loa_hi, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.axhline(loa_lo, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)

        display_target = pretty_region_name(target)
        style_axes(
            ax,
            display_target,
            "Mean of reference & predicted SUVR",
            "Predicted − Reference SUVR",
        )
        stats_text = f"Bias = {bias:.3f}\n+1.96 SD = {loa_hi:.3f}\n−1.96 SD = {loa_lo:.3f}"
        ax.text(
            0.96,
            0.96,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=TICK_SIZE,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    hide_unused_axes(axes, len(targets), n_rows * n_cols, n_cols)
    add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(targets))])

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def make_suvr_distribution_panel(
    demo_path: Path,
    out_dir: Path,
    targets: list[str],
    title: str,
    filename: str,
):
    df_demo = pd.read_csv(demo_path)
    targets = [t for t in order_targets(targets) if t in df_demo.columns]
    if not targets:
        return

    n_cols = 2 if len(targets) > 1 else 1
    n_rows = math.ceil(len(targets) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.6 * n_rows), squeeze=False)

    single_plot = len(targets) == 1
    for idx, target in enumerate(targets):
        r = idx // n_cols
        c = idx % n_cols
        ax = axes[r][c]

        values = pd.to_numeric(df_demo[target], errors="coerce").dropna()
        if values.empty:
            ax.set_visible(False)
            continue

        sns.histplot(values, bins=22, kde=True, ax=ax, color=SEABORN_COLORS[0])
        if single_plot:
            plot_title = title
        else:
            target_label = format_suvr_label(pretty_region_name(target))
            plot_title = target_label.replace(" SUVR", "")
        style_axes(
            ax,
            plot_title,
            "SUVR",
            "Count",
        )

    hide_unused_axes(axes, len(targets), n_rows * n_cols, n_cols)
    if not single_plot:
        add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(targets))], xytext=(-3, 2), fontsize=13)

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


SUBGROUP_COLUMNS = [
    ("dx_grouped", "Diagnosis"),
    ("site", "Site"),
    ("gender", "Sex"),
    ("apoe", "APOE"),
    ("amyloid_status", "Amyloid status"),
    ("age_group", "Age group"),
    ("CDR", "CDR"),
]

_AGE_BIN_EDGES = [0, 60, 70, 80, 90, 200]
_AGE_BIN_LABELS = ["<60", "60-70", "70-80", "80-90", "90+"]


def bin_age_group(age: pd.Series) -> pd.Series:
    return pd.cut(pd.to_numeric(age, errors="coerce"), bins=_AGE_BIN_EDGES, labels=_AGE_BIN_LABELS, right=False)


def _subgroup_order(subj: pd.DataFrame, col: str) -> list[str]:
    if col == "site":
        return list(subj.groupby("site", observed=False)["mae"].median().sort_values().index)
    if col == "dx_grouped":
        present = set(subj["dx_grouped"].unique())
        return [d for d in ["CU", "MCI", "AlzCS dem", "Other"] if d in present]
    if col == "age_group":
        present = set(subj["age_group"].astype("string").dropna().unique())
        return [a for a in _AGE_BIN_LABELS if a in present]
    return get_display_order(subj[col], col)


def make_subgroup_mae_panel(df_long: pd.DataFrame, out_dir: Path, filename: str = "mae_subgroup_panel.png", n_cols: int = 3, min_group_n: int = 2):
    """Per-subject MAE boxplots across whichever subgroup columns are available in `df_long`.

    Expects `df_long` to contain `ID_ind`/`ID`, `y`, `pred`, plus whatever of
    SUBGROUP_COLUMNS (or `age`, binned into `age_group`) are present.
    Computes per-subject MAE as the subject-wise mean absolute error across targets.
    """
    df = df_long.copy()
    id_col = None
    for candidate in ("ID_ind", "ID", "subject_id"):
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        raise ValueError("No subject ID column found in dataframe (expected ID_ind or ID)")

    if "age" in df.columns and "age_group" not in df.columns:
        df["age_group"] = bin_age_group(df["age"])

    df["abs_error"] = (pd.to_numeric(df.get("pred"), errors="coerce") - pd.to_numeric(df.get("y"), errors="coerce")).abs()
    subj = df.groupby(id_col, observed=False).agg(mae=("abs_error", "mean")).reset_index()

    for col, _ in SUBGROUP_COLUMNS:
        if col in df.columns:
            mapping = df.dropna(subset=[col]).drop_duplicates(subset=[id_col]).set_index(id_col)[col]
            subj[col] = subj[id_col].map(mapping).astype("string").fillna("NA")

    present_cols = [(col, label) for col, label in SUBGROUP_COLUMNS if col in subj.columns and subj[col].nunique() > 1]
    if not present_cols:
        return

    n = len(present_cols)
    n_cols = min(n_cols, n)
    n_rows = math.ceil(n / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 4.8 * n_rows), squeeze=False)

    for idx, (col, label) in enumerate(present_cols):
        r, c = idx // n_cols, idx % n_cols
        ax = axes[r][c]

        order = [o for o in _subgroup_order(subj, col) if (subj[col] == o).sum() >= min_group_n]
        if len(order) < 2:
            ax.set_visible(False)
            continue

        plot_df = subj[subj[col].isin(order)]
        palette = get_category_palette(order)
        sns.boxplot(data=plot_df, x=col, y="mae", order=order, ax=ax, palette=palette, width=0.6, fliersize=0)
        for i, grp in enumerate(order):
            vals = plot_df.loc[plot_df[col] == grp, "mae"].dropna().to_numpy()
            if vals.size == 0:
                continue
            rng = np.random.default_rng(seed=idx)
            xs = np.full(len(vals), i) + rng.normal(0, 0.08, size=len(vals))
            ax.scatter(xs, vals, color=palette[grp], edgecolor="white", linewidth=0.4, s=24, alpha=0.75, zorder=5)

        counts = [int((plot_df[col] == val).sum()) for val in order]
        ax.set_xticklabels([f"{val}\n(n={cnt})" for val, cnt in zip(order, counts)], fontsize=TICK_SIZE)
        ax.set_xlabel("")
        ax.set_ylabel("MAE (SUVR)" if c == 0 else "")
        ax.set_title(label, fontsize=LABEL_SIZE)
        ax.grid(axis="y", alpha=0.25)

    hide_unused_axes(axes, len(present_cols), n_rows * n_cols, n_cols)
    add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(present_cols))], xytext=(-10, 6), fontsize=13)

    y_max = float(np.nanmax(subj["mae"].to_numpy(dtype=float))) if len(subj) else np.nan
    if np.isfinite(y_max) and y_max > 0:
        for ax_row in axes:
            for ax_ in ax_row:
                if ax_.get_visible():
                    ax_.set_ylim(-0.05 * y_max, y_max * 1.08)

    finalize_figure(fig, rect=(0.0, 0.0, 0.995, 0.995))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


# ------------------------------
# Classification (visual-read) figure builders
# ------------------------------
CLASS_LABELS = {0: "Negative", 1: "Positive"}
CLASS_PALETTE = {"Negative": CUSTOM_PALETTE[0], "Positive": CUSTOM_PALETTE[1]}


def make_class_balance_panel(
    df_demo: pd.DataFrame,
    out_dir: Path,
    filename: str = "visual_read_class_balance.png",
    target_col: str = "visual_read",
    group_col: str = "site",
    title: str = "Visual read distribution",
):
    """Overall positive/negative counts, plus a breakdown by `group_col` if present."""
    df = df_demo.copy()
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col])
    if df.empty:
        return
    df["_label"] = df[target_col].round().astype(int).map(CLASS_LABELS)
    order = [label for label in ("Negative", "Positive") if label in set(df["_label"])]

    has_group = group_col in df.columns and df[group_col].notna().any()
    n_cols = 2 if has_group else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.6 * n_cols, 5.0), squeeze=False)
    axes = axes[0]

    ax = axes[0]
    counts = df["_label"].value_counts().reindex(order)
    sns.barplot(x=order, y=counts.to_numpy(), hue=order, order=order, hue_order=order,
                palette=[CLASS_PALETTE[o] for o in order], ax=ax, legend=False)
    for i, v in enumerate(counts.to_numpy()):
        ax.text(i, v, f"n={int(v)}", ha="center", va="bottom", fontsize=TICK_SIZE)
    style_axes(ax, title, "Visual read", "Count")

    if has_group:
        ax = axes[1]
        tmp = df[[group_col, "_label"]].copy()
        tmp[group_col] = tmp[group_col].astype("string").fillna("NA")
        group_order = get_display_order(tmp[group_col], group_col)
        sns.countplot(data=tmp, x=group_col, hue="_label", order=group_order, hue_order=order,
                      palette=[CLASS_PALETTE[o] for o in order], ax=ax)
        style_axes(ax, f"{title} by {group_col}", group_col, "Count", xrotation=20)
        style_legend(ax, title="Visual read", loc="best")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def compute_classification_stats(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {"threshold": threshold, **compute_classification_stats_from_preds(y_true, y_pred)}


def compute_classification_stats_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    accuracy = (tp + tn) / n if n > 0 else np.nan
    balanced_accuracy = np.nanmean([sensitivity, specificity])
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan  # == PPV
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if precision and sensitivity and (precision + sensitivity) > 0 else np.nan)
    mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else np.nan

    return {
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": accuracy, "sensitivity": sensitivity, "specificity": specificity,
        "ppv": precision, "npv": npv,
        "balanced_accuracy": balanced_accuracy, "f1": f1, "mcc": mcc,
    }


def make_roc_confusion_panel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    out_dir: Path,
    filename: str = "visual_read_roc_confusion_panel.png",
    stats_csv_path: Path | None = None,
):
    """Two-panel figure: (A) ROC curve with AUC, (B) confusion matrix from the model's
    actual predicted visual_read (0/1, already decided at inference time), not a
    threshold searched post-hoc on this same set."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.asarray(y_pred)
    mask = np.isfinite(y_true) & np.isfinite(y_prob) & np.isfinite(y_pred)
    y_true, y_prob, y_pred = y_true[mask].astype(int), y_prob[mask], y_pred[mask].astype(int)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), squeeze=False)

    ax = axes[0][0]
    ax.plot(fpr, tpr, color=SEABORN_COLORS[0], linewidth=2.2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, alpha=0.6)
    style_axes(ax, "ROC curve: agreement with the visual read", "Disagreement with Read −", "Agreement with Read +")
    style_legend(ax, loc="lower right")

    ax = axes[0][1]
    stats_pred = compute_classification_stats_from_preds(y_true, y_pred)
    cm = np.array([[stats_pred["tn"], stats_pred["fp"]], [stats_pred["fn"], stats_pred["tp"]]])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Negative", "Positive"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=LABEL_SIZE,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    style_axes(ax, "Confusion matrix (model prediction)", "Predicted", "Reference (clinical read)")
    ax.grid(False)

    add_panel_labels(axes, ["A", "B"])
    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)

    if stats_csv_path is not None:
        rows = [{"auc": auc, "auprc": auprc, **stats_pred}]
        pd.DataFrame(rows).to_csv(stats_csv_path, index=False)


def make_pr_curve_panel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: Path,
    filename: str = "visual_read_pr_curve.png",
):
    """Precision-recall curve with AUPRC, the threshold-free companion to the ROC panel.
    Under class imbalance, ROC can look deceptively good (true-negative rate dominates),
    while PR curves show the real operating-point tradeoffs. The no-skill baseline plotted
    is the actual positive-class prevalence, not 0.5 - the correct PR chance level."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true, y_prob = y_true[mask].astype(int), y_prob[mask]
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc = float(average_precision_score(y_true, y_prob))
    prevalence = float(y_true.mean())  # correct PR no-skill baseline, not 0.5

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(recall, precision, color=SEABORN_COLORS[0], linewidth=2.2, label=f"AUPRC = {auprc:.3f}")
    ax.axhline(prevalence, linestyle="--", color="gray", linewidth=1.2, alpha=0.6,
               label=f"No-skill (prevalence) = {prevalence:.3f}")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.02, 1.02)
    style_axes(ax, "Precision-recall curve: agreement with clinical read", "Positive agreement (recall)", "Precision (PPV)")
    style_legend(ax, loc="best")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def make_probability_by_class_panel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    out_dir: Path,
    filename: str = "visual_read_probability_by_class.png",
):
    """KDE of predicted probability, split by true clinical-read class - a sanity check for
    whether class reweighting (--class_weight_cls) is already doing most of the work of
    separating the classes, and whether the chosen decision threshold sits in a sparse or
    dense region of either distribution."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true, y_prob = y_true[mask].astype(int), y_prob[mask]
    if len(y_true) == 0:
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    labels = {0: "Negative (clinical read)", 1: "Positive (clinical read)"}
    colors = {0: SEABORN_COLORS[0], 1: SEABORN_COLORS[1]}
    kde_vals = {}
    for cls in (0, 1):
        vals = y_prob[y_true == cls]
        if len(vals) >= 2:
            sns.kdeplot(vals, ax=ax, color=colors[cls], linewidth=2.2, fill=True, alpha=0.35,
                        label=f"{labels[cls]} (n={len(vals)})")
            kde_vals[cls] = vals
        elif len(vals) == 1:
            ax.axvline(vals[0], color=colors[cls], linewidth=2.2, label=f"{labels[cls]} (n=1)")

    # Rug ticks (actual values) drawn after all KDE curves - each kdeplot() call autoscales
    # the y-axis, which would otherwise clip an earlier rugplot()'s bottom margin extension.
    # A small/near-constant subgroup (e.g. a tiny imbalanced CV fold) can make the KDE
    # degenerate into a razor-thin spike; the rug keeps the actual values legible regardless.
    for cls, vals in kde_vals.items():
        sns.rugplot(vals, ax=ax, color=colors[cls], height=0.05, linewidth=1.6, alpha=0.8)

    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.6,
               label=f"Decision threshold = {threshold:.3f}")
    ax.set_xlim(-0.02, 1.02)
    style_axes(ax, "Model probability by visual read", "Model probability", "Density")
    style_legend(ax, loc="best")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


CONFUSION_CATEGORY_LABELS = {
    (0, 0): "True Negative",
    (1, 1): "True Positive",
    (0, 1): "False Positive",
    (1, 0): "False Negative",
}
CONFUSION_CATEGORY_ORDER = ["True Negative", "True Positive", "False Positive", "False Negative"]
CONFUSION_CATEGORY_PALETTE = {
    "True Negative": CUSTOM_PALETTE[0],   # blue
    "True Positive": CUSTOM_PALETTE[3],   # green
    "False Positive": CUSTOM_PALETTE[1],  # red
    "False Negative": CUSTOM_PALETTE[4],  # yellow
}

# (model, human) 0/1 pair for each category, used to render anything shown to a viewer
# (legend labels, axis ticks) as "Model X, Visual read Y" instead of True/False
# Positive/Negative - the clinical visual read isn't itself ground truth, so the TP/FP
# convention bakes in an assumption the whole discordant-case analysis is questioning.
# CONFUSION_CATEGORY_LABELS/ORDER/PALETTE above stay as the standard stats vocabulary
# (sensitivity/specificity math, dict keys, CSV columns) - this mapping only controls
# display text.
CONFUSION_CATEGORY_MODEL_HUMAN = {
    "True Negative": (0, 0),
    "True Positive": (1, 1),
    "False Positive": (1, 0),
    "False Negative": (0, 1),
}


_SIGN = {0: "−", 1: "+"}  # minus sign (U+2212), not a hyphen - renders as a proper +/- pair


def confusion_display_label(category: str, multiline: bool = False) -> str:
    model_val, human_val = CONFUSION_CATEGORY_MODEL_HUMAN[category]
    sep = " /\n" if multiline else " / "
    return f"Model {_SIGN[model_val]}{sep}Read {_SIGN[human_val]}"


def make_confusion_category_distribution_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    value_col: str = "Universal",
    value_label: str | None = None,
    filename: str = "visual_read_universal_suvr_by_outcome.png",
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Density (KDE) of a continuous variable (e.g. the Universal tau SUVR composite),
    one line per confusion-matrix category (TP/TN/FP/FN) using the model's actual
    predicted visual_read - shows whether discordant cases (FP/FN) sit near the
    decision boundary rather than being clear-cut model errors."""
    if value_col not in df_demo.columns:
        print(f"[WARNING] '{value_col}' not found in demographics table; skipping confusion-category distribution panel.")
        return

    df = pd.merge(
        df_preds[[id_col_preds, "y", "pred"]],
        df_demo[[id_col_demo, value_col]],
        left_on=id_col_preds, right_on=id_col_demo, how="left",
    )
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["y", "pred", value_col])
    if df.empty or df["y"].nunique() < 2:
        return

    y_true = df["y"].astype(int).to_numpy()
    y_pred = df["pred"].astype(int).to_numpy()

    df["_category"] = [CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_true, y_pred)]

    order = [c for c in CONFUSION_CATEGORY_ORDER if (df["_category"] == c).sum() >= 2]
    if not order:
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for category in order:
        vals = df.loc[df["_category"] == category, value_col]
        sns.kdeplot(vals, ax=ax, color=CONFUSION_CATEGORY_PALETTE[category], linewidth=2.2,
                    label=f"{confusion_display_label(category)} (n={len(vals)})")

    # KDE's gaussian tails (plus any rare high outliers) can stretch the x-axis far past
    # where scans actually concentrate, compressing the interesting part of the curve into
    # a sliver. Clip the view to the 1st-99th percentile of the data (not the KDE's own
    # range) so the bulk of the distribution is legible; the small cut tails are a display
    # choice, not a change to the underlying density estimate.
    lo, hi = np.percentile(df[value_col], [1, 99])
    if hi > lo:
        pad = (hi - lo) * 0.05
        ax.set_xlim(lo - pad, hi + pad)

    label = value_label or value_col
    style_axes(ax, f"{label} by model and visual read", label, "Density")
    style_legend(ax, loc="best")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def make_confusion_category_categorical_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    cat_col: str = "apoe",
    cat_label: str | None = None,
    filename: str | None = None,
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Within-group proportion of a categorical variable (e.g. APOE e4 carrier status),
    one group of bars per confusion-matrix category (TP/TN/FP/FN) - an AD-epidemiology
    construct-validity check: true positives should skew toward known AD risk factors
    (APOE e4 carriage, etc.) more than true negatives, and discordant cases are the
    interesting middle ground. Normalized within each category (not raw counts) since
    FP/FN groups are typically much smaller than TP/TN."""
    if cat_col not in df_demo.columns:
        print(f"[WARNING] '{cat_col}' not found in demographics table; skipping confusion-category categorical panel.")
        return

    df = pd.merge(
        df_preds[[id_col_preds, "y", "pred"]],
        df_demo[[id_col_demo, cat_col]],
        left_on=id_col_preds, right_on=id_col_demo, how="left",
    )
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df = df.dropna(subset=["y", "pred", cat_col])
    if df.empty or df["y"].nunique() < 2:
        return

    y_true = df["y"].astype(int).to_numpy()
    y_pred = df["pred"].astype(int).to_numpy()
    df["_category"] = [CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_true, y_pred)]
    df[cat_col] = df[cat_col].astype("string").fillna("NA")

    order = [c for c in CONFUSION_CATEGORY_ORDER if (df["_category"] == c).sum() >= 2]
    if not order:
        return

    cat_order = get_display_order(df[cat_col], cat_col)
    proportions = (
        df.groupby("_category")[cat_col]
        .value_counts(normalize=True)
        .rename("proportion")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.barplot(
        data=proportions, x="_category", y="proportion", hue=cat_col,
        order=order, hue_order=cat_order, ax=ax,
    )
    label = cat_label or cat_col
    counts = df["_category"].value_counts()
    xticklabels = [f"{confusion_display_label(c, multiline=True)}\n(n={counts.get(c, 0)})" for c in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(xticklabels)
    style_axes(ax, f"{label} by model and visual read", "", "Proportion within group")
    style_legend(ax, title=label, loc="best")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / (filename or f"visual_read_{cat_col}_by_outcome.png"), dpi=300)
    plt.close(fig)


# Subgroup figures show disagreement, not sensitivity/specificity: the visual read is the
# reference, not the truth, so "Model − / Visual read + in 52% of A4's read-positive scans"
# reads more directly than "sensitivity 48%". metric -> (disagreeing category, the read group
# it is counted in). Same numbers: disagreement = 1 − sensitivity (or 1 − specificity).
SUBGROUP_DISAGREEMENT = {
    "sensitivity": ("False Negative", "Read + scans"),
    "specificity": ("False Positive", "Read − scans"),
}


def _wrap_level(level, width: int = 12) -> str:
    """Break a long group name at its spaces so neighbouring tick labels do not collide."""
    words, lines, line = str(level).split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


def make_subgroup_disagreement_panel(
    stats_df: pd.DataFrame,
    out_dir: Path,
    metrics: list[str],
    p_fdr: dict | None = None,
    filename: str = "visual_read_subgroup_disagreement.png",
    title: str | None = None,
) -> bool:
    """One variable's groups on the x-axis, how often the model disagrees with the read in each
    group on the y-axis (dot = %, whisker = Wilson 95% CI, label = "k of n" scans). One panel per
    metric in `metrics` ("sensitivity" -> Model − among visual read + scans, "specificity" ->
    Model + among visual read − scans; see SUBGROUP_DISAGREEMENT), coloured like that discordant
    group everywhere else. Higher = more disagreement. `p_fdr` (metric -> FDR-corrected p of the
    group comparison) is printed under each panel title. No all-scans reference line: the test
    compares the groups with each other.

    `stats_df` needs columns: variable, level, plus <metric>_lo, <metric>_hi, <metric>_k,
    <metric>_n per metric (agreement counts, as written by level_stats).
    """
    metrics = [m for m in metrics if m in SUBGROUP_DISAGREEMENT and f"{m}_n" in stats_df.columns]
    if stats_df.empty or not metrics:
        print(f"[skip] {filename}: no subgroup statistics to plot.")
        return False

    sub = stats_df.reset_index(drop=True)
    fig, axes = plt.subplots(1, len(metrics), squeeze=False,
                             figsize=(max(6.2, 1.25 * len(sub) + 1.6) * len(metrics), 5.0))  # 6.2: room for the titles with 2 groups
    xs = np.arange(len(sub))
    for ax, metric in zip(axes[0], metrics):
        category, read_group = SUBGROUP_DISAGREEMENT[metric]
        color = CONFUSION_CATEGORY_PALETTE[category]
        n = pd.to_numeric(sub[f"{metric}_n"], errors="coerce")
        k = n - pd.to_numeric(sub[f"{metric}_k"], errors="coerce")
        value = k / n
        lo, hi = 1 - pd.to_numeric(sub[f"{metric}_hi"], errors="coerce"), 1 - pd.to_numeric(sub[f"{metric}_lo"], errors="coerce")
        for x in xs:
            if not np.isfinite(value[x]):
                continue
            ax.vlines(x, lo[x], hi[x], color="#999999", linewidth=2.2, zorder=2)
            ax.scatter(x, value[x], s=120, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(f"{value[x]:.0%}", (x, value[x]), textcoords="offset points", xytext=(9, 0),
                        va="center", fontsize=TICK_SIZE - 1, color="#333333")

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{_wrap_level(level)}\n({int(kk)} of {int(nn)})" if np.isfinite(nn) else _wrap_level(level)
                            for level, kk, nn in zip(sub["level"], k, n)], fontsize=TICK_SIZE - 1)
        ax.set_xlim(-0.6, len(sub) - 0.4)
        top = np.nanmax(hi) if np.isfinite(hi).any() else 1.0
        ax.set_ylim(0, min(1.0, np.ceil((top + 0.05) * 10) / 10))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_ylabel(f"{confusion_display_label(category)} (%)", fontsize=LABEL_SIZE - 2)
        p = (p_fdr or {}).get(metric)
        p_text = f" (FDR p = {p:.2g})" if p is not None and np.isfinite(p) else ""
        ax.set_title(f"{read_group}{p_text}", fontsize=TITLE_SIZE - 5)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(with_set(title or str(sub["variable"].iloc[0])), fontsize=TITLE_SIZE - 2)
    finalize_figure(fig, rect=(0.0, 0.0, 1.0, 1.0))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)
    return True


# ------------------------------
# Subgroup analysis (shared by analyze_subgroup_performance_visual_read.py / _suvr.py)
# ------------------------------
SUBGROUP_MIN_LEVEL_N = 10  # a level below this is reported in the csv but not tested or plotted

# Levels reported in the csv but never tested or plotted, whatever their size. "Other" diagnosis is
# a mix of non-AD conditions (FTD, DLB, psychiatric, ...), so a difference driven by it cannot be
# read as a diagnosis effect - and the model saw too few such scans in training (~1%) to judge.
SUBGROUP_DESCRIBED_ONLY = {"_g_dx": ["Other"]}


def external_figures_dir(run_dir: Path, dataset: str) -> Path:
    """Figure folder of an external set: <run_dir>/validation/figures_<set>, e.g. figures_avid for AVID_unseen
    (each external set its own folder, so several external sets never overwrite each other)."""
    return Path(run_dir) / "validation" / f"figures_{external_name(dataset).lower()}"


def resolve_predictions_csv(run_dir: Path, dataset: str) -> tuple[Path, Path]:
    """(predictions csv, figure output dir) for a run, with the same priority as the other
    results_plotting scripts: a run_val.py zero-shot external validation result first (figures to
    <run_dir>/validation/figures_<set>), then the run's own held-out test result (figures to
    <run_dir>/figures)."""
    zeroshot = sorted((run_dir / "validation").glob(f"External_validation_{dataset}__*_zeroshot_results.csv"))
    if zeroshot:
        return zeroshot[0], external_figures_dir(run_dir, dataset)
    preds_path = resolve_existing_path(
        [
            run_dir / "validation" / dataset / f"Test_{dataset}_results.csv",
            run_dir / "evaluation" / dataset / f"Eval_{dataset}_results.csv",
        ],
        "predictions csv",
    )
    return preds_path, run_dir / "figures"


def add_subgroup_columns(df: pd.DataFrame, female_code: float = 2) -> list[tuple[str, str, list]]:
    """Adds one categorical column per subgroup variable; returns [(column, display name, levels)].

    The list is fixed in advance and chosen so no two variables mostly describe the same people:
    diagnosis, sex, APOE e4, amyloid status, site. Cognitive status, CDR and cognitive x amyloid
    are deliberately absent - they largely repeat diagnosis, and testing them too would both
    inflate the FDR family and invite comparing overlapping groups as if they were separate.
    Age is not here either: each script tests it as a continuous number, never in bands.

    A variable is skipped when its source column is missing or it has a single level (e.g. site
    in a single-site external cohort such as AVID).
    """
    out = []

    def add(col, name, series, order):
        series = series.astype("string")
        df[col] = series
        present = set(series.dropna().unique())
        levels = [level for level in order if level in present]
        if len(levels) >= 2:
            out.append((col, name, levels))

    if "dx" in df.columns:
        dx = combine_dx_groups(df["dx"]).replace({"AlzCS dem": "AD dementia"})
        add("_g_dx", "Diagnosis", dx, ["CU", "MCI", "AD dementia"])  # "Other": see SUBGROUP_DESCRIBED_ONLY
    if "gender" in df.columns:
        sex = pd.to_numeric(df["gender"], errors="coerce")
        add("_g_sex", "Sex", sex.map(lambda v: pd.NA if pd.isna(v) else ("Female" if v == female_code else "Male")),
            ["Female", "Male"])
    if "apoe" in df.columns:
        apoe = pd.to_numeric(df["apoe"], errors="coerce")
        add("_g_apoe", "APOE ε4", apoe.map({0: "Non-carrier", 1: "Carrier"}), ["Non-carrier", "Carrier"])
    if "amyloid_status" in df.columns:
        amy = pd.to_numeric(df["amyloid_status"], errors="coerce")
        add("_g_amy", "Amyloid status", amy.map({0: "Aβ negative", 1: "Aβ positive"}),
            ["Aβ negative", "Aβ positive"])
    if "site" in df.columns:
        site = df["site"].astype("string")
        add("_g_site", "Site", site, sorted(site.dropna().unique()))
    return out


def within_strata_permutation_test(values, covariate, strata, n_perm: int = 10000, seed: int = 0):
    """Is `values` associated with `covariate` once `strata` is accounted for?

    Used for "does CDR-SB matter beyond diagnosis": both are ranked, each is compared only against
    people in the same stratum (diagnosis), and the p-value comes from shuffling the covariate
    within each stratum - so a difference that diagnosis alone explains cannot make it
    significant. No model is fitted, so it copes with CDR-SB's pile of zeros and with a diagnosis
    group where the model happens to be right every time.

    Returns (statistic, p): the statistic is a within-stratum rank correlation (-1..1; positive =
    higher covariate goes with higher values), the p-value is two-sided.
    """
    a = stats.rankdata(np.asarray(values, dtype=float))
    c = stats.rankdata(np.asarray(covariate, dtype=float))
    codes = pd.factorize(pd.Series(strata).astype("string"))[0]
    a_c, c_c = a.copy(), c.copy()
    for s in np.unique(codes):
        idx = codes == s
        a_c[idx] -= a[idx].mean()
        c_c[idx] -= c[idx].mean()
    denom = np.sqrt((a_c ** 2).sum() * (c_c ** 2).sum())
    if denom == 0:
        return np.nan, np.nan
    observed = (a_c * c_c).sum() / denom

    rng = np.random.default_rng(seed)
    perms = np.empty((n_perm, len(c_c)))
    for s in np.unique(codes):
        idx = np.flatnonzero(codes == s)
        perms[:, idx] = rng.permuted(np.tile(c_c[idx], (n_perm, 1)), axis=1)
    null = perms @ a_c / denom
    p_value = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (n_perm + 1)
    return float(observed), float(p_value)


def report_missing_by_site(df: pd.DataFrame, col: str, label: str) -> None:
    """Print how many scans lack `col`, and name any site where it is missing for every scan
    (e.g. a cohort that never collected CDR-SB) - those sites silently drop out of that test."""
    missing = pd.to_numeric(df[col], errors="coerce").isna()
    if not missing.any():
        return
    msg = f"[note] {label}: missing for {int(missing.sum())}/{len(df)} scans, which are left out of that test"
    if "site" in df.columns:
        by_site = missing.groupby(df["site"].astype("string")).mean()
        absent = list(by_site[by_site == 1].index)
        if absent:
            msg += f" (no {label} at all for site: {', '.join(absent)})"
    print(msg)


def _subgroup_panel_grid(n_panels: int, panel_w: float, panel_h: float):
    """At most two panels per row, so a 4-region figure stays readable on a slide."""
    n_cols = min(2, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    if n_panels == 1:
        panel_w = max(panel_w, 5.4)  # room for the two-line figure title
    return plt.subplots(n_rows, n_cols, squeeze=False, sharey=True,
                        figsize=(panel_w * n_cols, panel_h * n_rows + 0.9))


def _finish_subgroup_grid(fig, axes, n_panels: int, ylabel: str, title: str):
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE - 2)
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=TITLE_SIZE)
    finalize_figure(fig, rect=(0.0, 0.0, 1.0, 1.0))  # tight_layout already makes room for the suptitle


def make_value_by_group_figure(
    panels: list[tuple[str, dict]],
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    """One panel per entry of `panels` = (panel title, {group label: values}): a box per group with
    every scan as a jittered dot on top and n under each group - the same style as
    make_subgroup_mae_panel, so the subgroup figures match the existing SUVR-error boxplots.
    Nothing else on it - the test behind the figure is in the csv."""
    panels = [(t, groups) for t, groups in panels if groups]
    if not panels:
        return False
    widest = max(len(groups) for _, groups in panels)
    fig, axes = _subgroup_panel_grid(len(panels), panel_w=max(3.6, 0.95 * widest + 1.4), panel_h=4.2)
    for idx, (ax, (panel_title, groups)) in enumerate(zip(axes.ravel(), panels)):
        groups = {str(k): np.asarray(v, dtype=float)[np.isfinite(np.asarray(v, dtype=float))]
                  for k, v in groups.items()}
        order = list(groups)
        palette = get_category_palette(order)
        long = pd.DataFrame([(k, v) for k, vals in groups.items() for v in vals], columns=["group", "value"])
        sns.boxplot(data=long, x="group", y="value", order=order, ax=ax, palette=palette, width=0.6, fliersize=0)
        rng = np.random.default_rng(seed=idx)
        for i, grp in enumerate(order):
            vals = groups[grp]
            ax.scatter(np.full(len(vals), i) + rng.normal(0, 0.08, size=len(vals)), vals, color=palette[grp],
                       edgecolor="white", linewidth=0.4, s=24, alpha=0.75, zorder=5)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{grp}\n(n={len(groups[grp])})" for grp in order], fontsize=TICK_SIZE)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(panel_title, fontsize=LABEL_SIZE)
        ax.grid(axis="y", alpha=0.25)
    if len(panels) > 1:
        add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(panels))], xytext=(-10, 6), fontsize=13)
    _finish_subgroup_grid(fig, axes, len(panels), ylabel, title)
    save_figure(fig, out_path, dpi=300)
    plt.close(fig)
    return True


def make_value_vs_continuous_figure(
    panels: list[tuple[str, np.ndarray, np.ndarray]],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    """One scatter panel per entry of `panels` = (panel title, x, y), with a straight-line fit as a
    guide to the trend. For a continuous variable (age), so it never has to be cut into bands."""
    panels = [(t, np.asarray(x, float), np.asarray(y, float)) for t, x, y in panels]
    panels = [(t, x[m], y[m]) for t, x, y in panels if (m := np.isfinite(x) & np.isfinite(y)).sum() >= 2]
    if not panels:
        return False
    fig, axes = _subgroup_panel_grid(len(panels), panel_w=4.6, panel_h=4.2)
    for ax, (panel_title, x, y) in zip(axes.ravel(), panels):
        ax.scatter(x, y, s=16, alpha=0.55, color=CUSTOM_PALETTE[0], edgecolor="none", zorder=2)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, intercept + slope * xs, color="black", linewidth=1.8, zorder=3)
        ax.set_title(f"{panel_title} (n={len(x)})", fontsize=TITLE_SIZE - 4, pad=8)
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE - 2)
        ax.grid(color="#DDDDDD", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    _finish_subgroup_grid(fig, axes, len(panels), ylabel, title)  # line = straight-line fit (say so in the caption)
    save_figure(fig, out_path, dpi=300)
    plt.close(fig)
    return True


def make_discordant_percentile_panel(
    df_cohort: pd.DataFrame,
    df_discordant: pd.DataFrame,
    out_dir: Path,
    suvr_cols: list[str],
    filename: str = "visual_read_discordant_suvr_percentiles.png",
    id_col_cohort: str = "ID_ind",
    id_col_discordant: str = "ID",
):
    """One small-multiple per SUVR region, showing where each discordant case (False
    Positive / False Negative) sits as a COHORT-RELATIVE PERCENTILE (0-100) on that region -
    `df_cohort` must already carry a f"{col}_percentile" column per region, ranked across the
    full run cohort (same convention as list_discordant_cases.py's quant_percentile /
    mtl_percentile, just extended to every region instead of only Universal/MesialTemporal).
    Deliberately no SUVR cutoff line is drawn - see list_discordant_cases.py's docstring for
    why no validated per-scan cutoff exists for these regions; this is purely relative
    standing within the sample, not a thresholded call."""
    percentile_cols = [f"{c}_percentile" for c in suvr_cols if f"{c}_percentile" in df_cohort.columns]
    if not percentile_cols:
        return

    df = pd.merge(
        df_discordant[[id_col_discordant, "category"]],
        df_cohort[[id_col_cohort] + percentile_cols],
        left_on=id_col_discordant, right_on=id_col_cohort, how="left",
    )
    df = df[df["category"].isin(DISCORDANT_CATEGORIES)]
    if df.empty:
        return

    order = [c for c in ["False Positive", "False Negative"] if (df["category"] == c).sum() > 0]
    regions = [c for c in suvr_cols if f"{c}_percentile" in df.columns]

    n_cols = min(3, len(regions))
    n_rows = math.ceil(len(regions) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 4.6 * n_rows), squeeze=False)

    rng = np.random.default_rng(seed=0)
    for idx, region in enumerate(regions):
        r, c = idx // n_cols, idx % n_cols
        ax = axes[r][c]
        pct_col = f"{region}_percentile"

        for cat in order:
            sub = df[df["category"] == cat]
            vals = pd.to_numeric(sub[pct_col], errors="coerce")
            valid = vals.notna()
            if not valid.any():
                continue
            x_center = order.index(cat)
            xs = x_center + rng.normal(0, 0.04, size=int(valid.sum()))
            ys = vals[valid].to_numpy()
            ax.scatter(xs, ys, s=70, color=CONFUSION_CATEGORY_PALETTE[cat],
                       edgecolor="white", linewidth=0.6, zorder=3)
            for xi, yi, case_id in zip(xs, ys, sub.loc[valid, id_col_discordant]):
                ax.annotate(str(case_id), (xi, yi), textcoords="offset points",
                            xytext=(7, 0), fontsize=TICK_SIZE - 3, va="center")

        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([confusion_display_label(cat, multiline=True) for cat in order], fontsize=TICK_SIZE - 1)
        ax.set_ylim(-3, 103)
        style_axes(ax, pretty_region_name(region), "", "Cohort percentile" if c == 0 else "")

    hide_unused_axes(axes, len(regions), n_rows * n_cols, n_cols)
    add_panel_labels(axes, [chr(ord("A") + i) for i in range(len(regions))], xytext=(-10, 6), fontsize=13)

    counts = df.drop_duplicates(subset=[id_col_discordant])["category"].value_counts()
    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=8,
               color=CONFUSION_CATEGORY_PALETTE[cat],
               label=f"{confusion_display_label(cat)} (n={int(counts.get(cat, 0))})")
        for cat in order
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=max(len(order), 1), fontsize=LEGEND_SIZE, frameon=True, fancybox=True,
               framealpha=0.9, edgecolor="0.75")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.88))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def _format_continuous_cell(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return "-"
    if len(vals) == 1:
        return f"{vals.iloc[0]:.1f} (n=1)"
    return f"{vals.mean():.1f} ± {vals.std():.1f}"


def _categorical_value_order(values: pd.Series, col: str) -> list[str]:
    """Numeric ascending order when every present value parses as a number (e.g. CDR's
    0/0.5/1/2/3), otherwise falls back to get_display_order's known preferred orders /
    frequency order - avoids an arbitrary frequency-sorted CDR scale."""
    present = values.astype("string").dropna().unique().tolist()
    try:
        return sorted(present, key=float)
    except (TypeError, ValueError):
        return get_display_order(values, col)


def _format_categorical_rows(col: str, label: str, group_series: dict) -> list[tuple]:
    non_null = [s for s in group_series.values() if s is not None and len(s) > 0]
    if not non_null:
        return []
    all_values = pd.concat([s.astype("string") for s in non_null])
    order = _categorical_value_order(all_values, col)

    rows = [(label,) + ("",) * len(group_series)]
    for val in order:
        row = [f"    {val}"]
        for s in group_series.values():
            if s is None or len(s) == 0:
                row.append("-")
                continue
            s_str = s.astype("string")
            n_total = int(s_str.notna().sum())
            n_val = int((s_str == val).sum())
            pct = (n_val / n_total * 100) if n_total > 0 else 0.0
            row.append(f"{n_val} ({pct:.0f}%)")
        rows.append(tuple(row))
    return rows


def make_discordant_demographics_table(
    df_cohort: pd.DataFrame,
    df_discordant: pd.DataFrame,
    out_dir: Path,
    continuous_cols: list[tuple],
    categorical_cols: list[tuple],
    filename: str = "visual_read_discordant_demographics_table.csv",
):
    """Descriptive-only characteristics table, saved as a csv (no p-values - these groups can be single
    digits) comparing each discordant group (False Positive / False Negative) against the
    full run cohort as a reference column. Categorical rows show raw counts AND
    within-group percentage; continuous rows show mean +/- SD (or the single value when a
    group has only one case). Column headers use the model-vs-visual-read phrasing
    (confusion_display_label) rather than the False Positive/Negative statistical
    vocabulary - the clinical visual read isn't itself ground truth, so that labeling bakes
    in an assumption this whole analysis is questioning; "False Positive"/"False Negative"
    stay as the internal `category` values (set by list_discordant_cases.py) used here only
    to select each group, not shown to the reader."""
    groups = {
        "False Positive": df_discordant[df_discordant["category"] == "False Positive"],
        "False Negative": df_discordant[df_discordant["category"] == "False Negative"],
        "Overall cohort": df_cohort,
    }
    display_names = {
        "False Positive": confusion_display_label("False Positive"),
        "False Negative": confusion_display_label("False Negative"),
        "Overall cohort": "Overall cohort",
    }
    col_labels = ["Characteristic"] + [f"{display_names[name]} (n={len(df)})" for name, df in groups.items()]

    rows = []
    for col, label in continuous_cols:
        if not any(col in df.columns for df in groups.values()):
            continue
        row = [label] + [
            _format_continuous_cell(df[col]) if col in df.columns else "-"
            for df in groups.values()
        ]
        rows.append(tuple(row))

    for col, label in categorical_cols:
        if not any(col in df.columns for df in groups.values()):
            continue
        group_series = {name: (df[col] if col in df.columns else None) for name, df in groups.items()}
        rows.extend(_format_categorical_rows(col, label, group_series))

    if not rows:
        return

    pd.DataFrame([list(r) for r in rows], columns=col_labels).to_csv(out_dir / filename, index=False)


# Flortaucipir (FTP) CenTauRz conversion, CTRz = slope * SUVR - intercept, per region, from
# Villemagne et al. 2023 (Alzheimer's & Dementia: DADM 15:e12454), Table 1 (CL-SPM
# pipeline). Only valid for SUVRs from the standard CenTauR pipeline with the CenTauR
# inferior-cerebellar reference region (confirmed for this dataset). CTRz > 2 is the
# CenTauR positivity convention, so the SUVR equivalent of CTRz = 2 is (2 + intercept) / slope.
CENTAUR_FTP_EQUATIONS = {
    "Universal": (13.63, 15.85),
    "MesialTemporal": (10.42, 12.11),
    "MetaTemporal": (12.95, 15.37),
    "TemporoParietal": (13.75, 15.92),
    "Frontal": (11.61, 13.01),
}
CENTAUR_FTP_CTRZ2_SUVR = {
    region: (2.0 + intercept) / slope for region, (slope, intercept) in CENTAUR_FTP_EQUATIONS.items()
}


CENTILOID_BIN_EDGES = [-np.inf, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, np.inf]
CENTILOID_BIN_LABELS = [
    "<-30", "-30–-20", "-20–-10", "-10–0",
    "0–10", "10–20", "20–30", "30–40", "40–50", "50–60",
    "60–70", "70–80", "80–90", "90–100", ">100",
]


def _plot_line(ax, df: pd.DataFrame, bin_labels, min_bin_n: int, color: str, label: str, metric_col: str = "_agree", show_n: bool = True):
    by_bin = df.groupby("_bin", observed=False)[metric_col].mean().reindex(bin_labels)
    n_by_bin = df.groupby("_bin", observed=False)[metric_col].size().reindex(bin_labels, fill_value=0)
    y = by_bin.where(n_by_bin >= min_bin_n)
    full_label = f"{label} (n={int(n_by_bin.sum())})" if show_n else label
    ax.plot(
        bin_labels, y, marker="o", markersize=7, linewidth=2.2,
        color=color, label=full_label, zorder=3,
    )


DISCORDANT_CATEGORIES = ["False Negative", "False Positive"]


def _plot_confusion_category_rates(ax, df: pd.DataFrame, bin_labels, min_bin_n: int, categories=None):
    """One line per confusion-matrix category - % of scans in that bin falling into each
    category. By default all 4 (TP/TN/FP/FN), summing to 100% per bin; pass
    categories=DISCORDANT_CATEGORIES for just the 2 discordant ones (FN/FP), which no longer
    sum to 100% but isolate where disagreement concentrates along the x-axis. Uses the same
    category colors as the rest of the deck (CONFUSION_CATEGORY_PALETTE) for visual
    consistency."""
    categories = categories or CONFUSION_CATEGORY_ORDER
    y_int = df["y"].astype(int)
    pred_int = df["pred"].astype(int)
    df = df.assign(_category=[CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_int, pred_int)])
    df["_in_category"] = 1.0
    for category in categories:
        sub = df[df["_category"] == category]
        by_bin = sub.groupby("_bin", observed=False)["_in_category"].sum().reindex(bin_labels, fill_value=0)
        n_by_bin = df.groupby("_bin", observed=False)["_in_category"].size().reindex(bin_labels, fill_value=0)
        pct = (by_bin / n_by_bin * 100).where(n_by_bin >= min_bin_n)
        ax.plot(
            bin_labels, pct, marker="o", markersize=7, linewidth=2.2,
            color=CONFUSION_CATEGORY_PALETTE[category], label=f"{confusion_display_label(category)} (n={int(by_bin.sum())})", zorder=3,
        )


def _plot_cutoff_agreement(ax, df: pd.DataFrame, bin_labels, min_bin_n: int, value_col: str, cutoff: float) -> int:
    """3 lines, matching Nadine's description of the reference figure: how often the model
    agrees with a binary call derived from thresholding value_col at cutoff, how often the
    clinical read agrees with that same cutoff call, and how often the model agrees with
    the clinical read directly - binned. Unlike the 4-category breakdown, this requires an
    actual positivity cutoff on value_col, which (apart from Centiloid) isn't literature-
    validated for individual scans - treat non-Centiloid cutoffs passed in as provisional.
    All 3 lines are computed over every scan (not a category subset like the 4-category
    breakdown), so they always share the same n - showing "(n=...)" on each line would just
    repeat the same number 3 times. Returns that shared n so the caller can show it once
    (e.g. in the title) instead."""
    quant_positive = (df[value_col] > cutoff).astype(int)
    df = df.assign(
        _model_vs_quant=(df["pred"] == quant_positive).astype(float) * 100,
        _human_vs_quant=(df["y"] == quant_positive).astype(float) * 100,
        _model_vs_human=(df["pred"] == df["y"]).astype(float) * 100,
    )
    _plot_line(ax, df, bin_labels, min_bin_n, CUSTOM_PALETTE[5], "Model agrees with quantitative cutoff", metric_col="_model_vs_quant", show_n=False)
    _plot_line(ax, df, bin_labels, min_bin_n, CUSTOM_PALETTE[1], "Human agrees with quantitative cutoff", metric_col="_human_vs_quant", show_n=False)
    _plot_line(ax, df, bin_labels, min_bin_n, CUSTOM_PALETTE[3], "Model agrees with human", metric_col="_model_vs_human", show_n=False)
    return len(df)


def make_agreement_by_centiloid_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    value_col: str = "CL",
    value_label: str = "Centiloid",
    group_col: str | None = None,
    group_label: str | None = None,
    cutoff: float | None = None,
    min_bin_n: int = 2,
    filename: str | None = None,
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Model/clinical-read classification outcome binned over quantitative amyloid burden,
    styled after Moscoso et al. 2025 (JAMA, https://doi.org/10.1001/jama.2025.7817) Fig 2:
    binned lines against a background histogram (right axis) of what fraction of scans fall
    in each bin. By default draws 4 lines, one per confusion-matrix category (TP/TN/FP/FN) -
    % of scans in that bin in each category, summing to 100% (see
    _plot_confusion_category_rates) - matching the reference figure convention. Bin edges
    match the source figure's Centiloid bins. Pass cutoff (e.g. 24.4, the Moscoso et al. 2025
    Centiloid positivity threshold) instead for a 3-line agreement view (model-vs-cutoff,
    human-vs-cutoff, model-vs-human; see _plot_cutoff_agreement). group_col (e.g. site) is a
    third mode comparing overall accuracy across subgroups. Modes are mutually exclusive;
    priority is group_col > cutoff > the default 4-category breakdown. Where the
    disagreements are as counts: make_disagreement_counts_by_value_panel."""
    if value_col not in df_demo.columns:
        print(f"[WARNING] '{value_col}' not found in demographics table; skipping agreement-by-{value_col} panel.")
        return

    merge_cols = [id_col_demo, value_col]
    has_group = group_col is not None and group_col in df_demo.columns
    if group_col is not None and not has_group:
        print(f"[WARNING] group_col '{group_col}' not found in demographics table; plotting a single overall line.")
    if has_group:
        merge_cols.append(group_col)

    df = pd.merge(
        df_preds[[id_col_preds, "y", "pred"]],
        df_demo[merge_cols],
        left_on=id_col_preds, right_on=id_col_demo, how="left",
    )
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["y", "pred", value_col])
    if df.empty:
        return

    df["_bin"] = pd.cut(df[value_col], bins=CENTILOID_BIN_EDGES, labels=CENTILOID_BIN_LABELS, right=False)
    df["_agree"] = (df["y"] == df["pred"]).astype(float)

    bin_counts = df["_bin"].value_counts().reindex(CENTILOID_BIN_LABELS, fill_value=0)
    pct_of_scans = bin_counts / bin_counts.sum() * 100

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax2 = ax.twinx()
    ax2.bar(CENTILOID_BIN_LABELS, pct_of_scans.to_numpy(), color="0.85", width=0.65, zorder=1)
    ax2.set_ylabel("Percentage of scans (%)", fontsize=LABEL_SIZE, color="0.6")
    ax2.tick_params(axis="y", labelsize=TICK_SIZE, color="0.6", labelcolor="0.6")
    ax2.spines["right"].set_color("0.6")
    ax2.grid(False)

    if has_group:
        groups = get_display_order(df[group_col], group_col)
        for i, g in enumerate(groups):
            _plot_line(ax, df[df[group_col] == g], CENTILOID_BIN_LABELS, min_bin_n, CUSTOM_PALETTE[i % len(CUSTOM_PALETTE)], str(g))
        ax.set_ylim(0, 1.05)
        _add_legend_avoidance_proxies(ax, CENTILOID_BIN_LABELS, pct_of_scans)
        style_legend(ax, title=group_label or group_col, loc="best", boxed=True)
        ylabel = "Accuracy"
        title = f"Model and visual read vs. {value_label}"
        default_filename = f"visual_read_agreement_by_{value_col.lower()}.png"
    elif cutoff is not None:
        n_total = _plot_cutoff_agreement(ax, df, CENTILOID_BIN_LABELS, min_bin_n, value_col, cutoff)
        ax.set_ylim(0, 105)
        _draw_cutoff_agreement_table(ax, "CL")
        ylabel = "Agreement (%)"
        title = f"Agreement vs. {value_label} (cutoff = {cutoff:g}, n={n_total})"
        default_filename = f"visual_read_agreement_vs_cutoff_by_{value_col.lower()}.png"
    else:
        _plot_confusion_category_rates(ax, df, CENTILOID_BIN_LABELS, min_bin_n)
        ax.set_ylim(-2, 102)
        _add_legend_avoidance_proxies(ax, CENTILOID_BIN_LABELS, pct_of_scans)
        style_legend(ax, loc="best", boxed=True)
        ylabel = "Percentage (%)"
        title = f"Model and visual read vs. {value_label}"
        default_filename = f"visual_read_agreement_by_{value_col.lower()}.png"

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    style_axes(ax, title, value_label, ylabel, xrotation=45)

    # The checkmark table sits outside the axes entirely (figure coordinates), so the plot
    # itself needs to be squeezed into the remaining left portion of the figure to leave it
    # room - otherwise it would overlap the ax2 percentage-of-scans axis and its label.
    finalize_figure(fig, rect=(0.0, 0.0, 0.74, 0.99) if cutoff is not None else (0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / (filename or default_filename), dpi=300)
    plt.close(fig)


def _quantile_bin_labels(series: pd.Series, n_bins: int):
    """Equal-count quantile bin edges/labels for a continuous column, with open-ended end
    labels ("<x" / ">x") - used where no validated per-scan clinical cutoff exists, so bins
    are data-driven rather than literature thresholds. Returns (None, None) if there isn't
    enough distinct data to form at least 2 bins."""
    n_bins = min(n_bins, series.nunique() - 1)
    if n_bins < 2:
        return None, None
    try:
        _, bin_edges = pd.qcut(series, q=n_bins, retbins=True, duplicates="drop")
    except ValueError:
        return None, None
    if len(bin_edges) < 3:
        return None, None

    labels = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            labels.append(f"<{hi:.2f}")
        elif i == len(bin_edges) - 2:
            labels.append(f">{lo:.2f}")
        else:
            labels.append(f"{lo:.2f}–{hi:.2f}")
    return bin_edges, labels


def _fixed_width_bin_labels(series: pd.Series, n_bins: int):
    """Fixed-width bin edges/labels spanning this column's actual min-max range. Unlike
    equal-count quantile bins (which are ~uniform population by construction and so make
    the background histogram trivially flat), fixed-width bins reveal the true shape of
    the distribution - e.g. a right-skewed SUVR distribution shows up as most scans
    concentrated in the lower bins, which is the whole point of drawing that histogram."""
    lo, hi = series.min(), series.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        return None, None
    bin_edges = np.linspace(lo, hi, n_bins + 1)
    labels = [f"{bin_edges[i]:.2f}–{bin_edges[i + 1]:.2f}" for i in range(n_bins)]
    return bin_edges, labels


_SUVR_BIN_STEPS = [round(0.9 + 0.1 * i, 1) for i in range(20)]  # 0.9, 1.0, ..., 2.8
SUVR_BIN_EDGES = [-np.inf] + _SUVR_BIN_STEPS + [np.inf]
SUVR_BIN_LABELS = (
    ["<0.9"]
    + [f"{_SUVR_BIN_STEPS[i]:.1f}–{_SUVR_BIN_STEPS[i + 1]:.1f}" for i in range(len(_SUVR_BIN_STEPS) - 1)]
    + [">2.8"]
)


def _density_adaptive_bin_labels(series: pd.Series, base_edges: list[float], min_count: int = 15):
    """Merges the fixed-width base bins together, walking low to high, until each merged
    bin clears min_count scans - fine resolution where the data concentrates, coarse bins
    in the sparse tail, with the breakpoints falling out of this run's own distribution
    rather than hand-picked. A final bin left under-powered after the walk is folded into
    the previous one rather than kept as its own under-powered bin."""
    s = series.dropna()
    counts, _ = np.histogram(s, bins=base_edges)

    merged_edges = [base_edges[0]]
    acc = 0
    for i, c in enumerate(counts):
        acc += c
        is_last = i == len(counts) - 1
        if not is_last and acc >= min_count:
            merged_edges.append(base_edges[i + 1])
            acc = 0
    merged_edges.append(base_edges[-1])

    if len(merged_edges) > 2:
        final_count = ((s >= merged_edges[-2]) & (s < merged_edges[-1])).sum()
        if final_count < min_count:
            del merged_edges[-2]

    labels = []
    for i in range(len(merged_edges) - 1):
        lo, hi = merged_edges[i], merged_edges[i + 1]
        if not np.isfinite(lo) and not np.isfinite(hi):
            # Everything landed in one bin (e.g. too little data to clear min_count
            # anywhere) - label with the actual observed range, not literal "<inf".
            labels.append(f"{s.min():.1f}–{s.max():.1f}" if len(s) else "all")
        elif not np.isfinite(lo):
            labels.append(f"<{hi:.1f}")
        elif not np.isfinite(hi):
            labels.append(f">{lo:.1f}")
        else:
            labels.append(f"{lo:.1f}–{hi:.1f}")
    return merged_edges, labels


def make_disagreement_counts_by_value_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    value_col: str,
    value_label: str | None = None,
    base_edges: list[float] = SUVR_BIN_EDGES,
    min_bin_count: int = 8,
    filename: str | None = None,
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Where along a quantitative scale (a regional tau SUVR, Centiloid) the model disagrees
    with the visual read, as scan counts: one panel per read group, one stacked bar per bin
    (agrees in grey, disagrees in that discordant group's colour, with its count on top). Counts
    rather than rates, so it answers both "where are the disagreements" and "how many are there":
    a rate line over a separate % histogram (the view this replaced) made a 20% rate in a
    small bin look like the main mass. Bins: base_edges merged low to high until each has
    >= min_bin_count scans (_density_adaptive_bin_labels), computed on all scans so both panels
    share the x-axis."""
    if value_col not in df_demo.columns:
        print(f"[WARNING] '{value_col}' not found in demographics table; skipping disagreement-by-{value_col} panel.")
        return
    df = pd.merge(df_preds[[id_col_preds, "y", "pred"]], df_demo[[id_col_demo, value_col]],
                  left_on=id_col_preds, right_on=id_col_demo, how="left")
    for col in ["y", "pred", value_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["y", "pred", value_col])
    if df.empty:
        return
    bin_edges, bin_labels = _density_adaptive_bin_labels(df[value_col], base_edges, min_bin_count)
    if len(bin_labels) < 2:
        return
    if base_edges is not SUVR_BIN_EDGES:  # e.g. Centiloid: whole numbers read better than "-30.0"
        bin_labels = [re.sub(r"\.0\b", "", label) for label in bin_labels]
    df["_bin"] = pd.cut(df[value_col], bins=bin_edges, labels=bin_labels, right=False)

    label_x = value_label or value_col
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    xs = np.arange(len(bin_labels))
    for ax, read in zip(axes, (1, 0)):
        agree_cat, disagree_cat = ("True Positive", "False Negative") if read else ("True Negative", "False Positive")
        sub = df[df["y"] == read]
        disagree = sub[sub["pred"] != read]["_bin"].value_counts().reindex(bin_labels, fill_value=0).to_numpy()
        agree = sub[sub["pred"] == read]["_bin"].value_counts().reindex(bin_labels, fill_value=0).to_numpy()
        ax.bar(xs, agree, width=0.7, color="0.82", label=confusion_display_label(agree_cat), zorder=2)
        ax.bar(xs, disagree, width=0.7, bottom=agree, color=CONFUSION_CATEGORY_PALETTE[disagree_cat],
               label=confusion_display_label(disagree_cat), zorder=2)
        for x, a, d in zip(xs, agree, disagree):
            if d:
                ax.annotate(str(d), (x, a + d), textcoords="offset points", xytext=(0, 3), ha="center",
                            fontsize=TICK_SIZE - 1, color="#333333")
        ax.set_ylim(0, max(1, (agree + disagree).max()) * 1.3)  # room for the count labels and legend
        ax.set_xticks(xs)
        ax.set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=TICK_SIZE - 1)
        ax.set_title(f"Read {_SIGN[read]} scans (n = {len(sub)})", fontsize=TITLE_SIZE - 4)
        ax.set_xlabel(label_x, fontsize=LABEL_SIZE - 2)
        ax.set_ylabel("Scans", fontsize=LABEL_SIZE - 2)
        ax.grid(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        style_legend(ax, loc="best")  # bars live on this axes, so "best" keeps the legend off them
    fig.suptitle(with_set(f"Disagreements by {label_x[:1].lower() + label_x[1:]}"), fontsize=TITLE_SIZE - 2)
    finalize_figure(fig, rect=(0.0, 0.0, 1.0, 1.0))
    save_figure(fig, out_dir / (filename or f"visual_read_discordant_by_{value_col.lower()}.png"), dpi=300)
    plt.close(fig)


def make_agreement_by_value_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    value_col: str,
    value_label: str | None = None,
    cutoff: float | None = None,
    cutoff_note: str = ", temp",
    min_bin_n: int = 2,
    min_bin_count: int = 8,
    group_col: str | None = None,
    group_label: str | None = None,
    filename: str | None = None,
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Same style as make_agreement_by_centiloid_panel (binned lines over a background
    histogram of % of scans per bin) but for a regional tau SUVR column. Starts from fixed
    0.1-wide bins (0.9 to 2.8, SUVR_BIN_EDGES) and merges them adjacently (low to high)
    until each cleared bin has >= min_bin_count scans (_density_adaptive_bin_labels) - fine
    resolution where this region's SUVR concentrates, coarse in its sparse tail, with
    breakpoints falling out of the run's own distribution rather than hand-picked, and
    computed independently per region since their distributions differ. min_bin_count only
    sets the merge-stopping threshold (every cleared bin is guaranteed >= min_bin_count
    scans); min_bin_n is the separate, much lower threshold below which a bin's point is
    dropped from the line entirely - as long as min_bin_count > min_bin_n (true by default),
    merged bins can get finer without opening gaps in the line. Pass cutoff for a 3-line
    agreement view instead (model-vs-cutoff, human-vs-cutoff, model-vs-human; see
    _plot_cutoff_agreement) - unlike Centiloid's 24.4, there's no literature-validated
    per-scan SUVR cutoff for any of these regions, so treat any cutoff passed here as
    provisional and say so if asked. group_col (e.g. site) is a third mode comparing overall
    accuracy across subgroups. Modes are mutually exclusive; priority is group_col > cutoff >
    the default 4-category breakdown. Where the disagreements are as counts:
    make_disagreement_counts_by_value_panel."""
    if value_col not in df_demo.columns:
        print(f"[WARNING] '{value_col}' not found in demographics table; skipping agreement-by-{value_col} panel.")
        return

    merge_cols = [id_col_demo, value_col]
    has_group = group_col is not None and group_col in df_demo.columns
    if group_col is not None and not has_group:
        print(f"[WARNING] group_col '{group_col}' not found in demographics table; plotting a single overall line.")
    if has_group:
        merge_cols.append(group_col)

    df = pd.merge(
        df_preds[[id_col_preds, "y", "pred"]],
        df_demo[merge_cols],
        left_on=id_col_preds, right_on=id_col_demo, how="left",
    )
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["y", "pred", value_col])
    if df.empty:
        return

    bin_edges, bin_labels = _density_adaptive_bin_labels(df[value_col], SUVR_BIN_EDGES, min_bin_count)
    if len(bin_labels) < 2:
        return
    df["_bin"] = pd.cut(df[value_col], bins=bin_edges, labels=bin_labels, right=False)
    df["_agree"] = (df["y"] == df["pred"]).astype(float)

    bin_counts = df["_bin"].value_counts().reindex(bin_labels, fill_value=0)
    pct_of_scans = bin_counts / bin_counts.sum() * 100

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax2 = ax.twinx()
    ax2.bar(bin_labels, pct_of_scans.to_numpy(), color="0.85", width=0.65, zorder=1)
    ax2.set_ylabel("Percentage of scans (%)", fontsize=LABEL_SIZE, color="0.6")
    ax2.tick_params(axis="y", labelsize=TICK_SIZE, color="0.6", labelcolor="0.6")
    ax2.spines["right"].set_color("0.6")
    ax2.grid(False)

    label_x = value_label or value_col

    if has_group:
        groups = get_display_order(df[group_col], group_col)
        for i, g in enumerate(groups):
            _plot_line(ax, df[df[group_col] == g], bin_labels, min_bin_n, CUSTOM_PALETTE[i % len(CUSTOM_PALETTE)], str(g))
        ax.set_ylim(0, 1.05)
        _add_legend_avoidance_proxies(ax, bin_labels, pct_of_scans)
        style_legend(ax, title=group_label or group_col, loc="best", boxed=True)
        ylabel = "Accuracy"
        title = f"Model and visual read vs. {label_x}"
        default_filename = f"visual_read_agreement_by_{value_col.lower()}.png"
    elif cutoff is not None:
        n_total = _plot_cutoff_agreement(ax, df, bin_labels, min_bin_n, value_col, cutoff)
        ax.set_ylim(0, 105)
        _draw_cutoff_agreement_table(ax, "SUVR")
        ylabel = "Agreement (%)"
        title = f"Agreement vs. {label_x} (cutoff = {cutoff:.2f}{cutoff_note}, n={n_total})"
        default_filename = f"visual_read_agreement_vs_cutoff_by_{value_col.lower()}.png"
    else:
        _plot_confusion_category_rates(ax, df, bin_labels, min_bin_n)
        ax.set_ylim(-2, 102)
        _add_legend_avoidance_proxies(ax, bin_labels, pct_of_scans)
        style_legend(ax, loc="best", boxed=True)
        ylabel = "Percentage (%)"
        title = f"Model and visual read vs. {label_x}"
        default_filename = f"visual_read_agreement_by_{value_col.lower()}.png"

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    style_axes(ax, title, label_x, ylabel, xrotation=30)

    # The checkmark table sits outside the axes entirely (figure coordinates), so the plot
    # itself needs to be squeezed into the remaining left portion of the figure to leave it
    # room - otherwise it would overlap the ax2 percentage-of-scans axis and its label.
    finalize_figure(fig, rect=(0.0, 0.0, 0.74, 0.99) if cutoff is not None else (0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / (filename or default_filename), dpi=300)
    plt.close(fig)


def make_classification_rate_by_value_panel(
    df_preds: pd.DataFrame,
    df_demo: pd.DataFrame,
    out_dir: Path,
    value_col: str,
    value_label: str | None = None,
    class_col: str = "y",
    class_labels: tuple[str, str] = ("Negative (clinical read)", "Positive (clinical read)"),
    n_bins: int = 6,
    filename: str | None = None,
    id_col_preds: str = "ID_ind",
    id_col_demo: str = "ID",
):
    """Percentage classified negative vs. positive, binned over a quantitative SUVR column -
    a calibration-style curve (same spirit as Moscoso et al. 2025's SUVR-vs-visual-read
    figures) showing where classification rate transitions as quantitative tau burden
    increases. Bins are data-driven equal-count quantiles of this run's own cohort, not a
    literature/clinical cutoff (none validated for individual scans in these regions) -
    end bins are shown open-ended ("<x" / ">x") since they're the sparsest, most
    extreme-tail portions of the distribution. class_col defaults to the clinical read
    (y); pass class_col="pred" to show the model's own call rate instead."""
    if value_col not in df_demo.columns:
        print(f"[WARNING] '{value_col}' not found in demographics table; skipping classification-rate-by-{value_col} panel.")
        return

    df = pd.merge(
        df_preds[[id_col_preds, class_col]],
        df_demo[[id_col_demo, value_col]],
        left_on=id_col_preds, right_on=id_col_demo, how="left",
    )
    df[class_col] = pd.to_numeric(df[class_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[class_col, value_col])
    if df.empty or df[class_col].nunique() < 2:
        return

    n_bins = min(n_bins, df[value_col].nunique() - 1)
    if n_bins < 2:
        return
    try:
        _, bin_edges = pd.qcut(df[value_col], q=n_bins, retbins=True, duplicates="drop")
    except ValueError:
        return
    if len(bin_edges) < 3:
        return

    labels = []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            labels.append(f"<{hi:.2f}")
        elif i == len(bin_edges) - 2:
            labels.append(f">{lo:.2f}")
        else:
            labels.append(f"{lo:.2f}–{hi:.2f}")
    df["_bin"] = pd.cut(df[value_col], bins=bin_edges, labels=labels, include_lowest=True)

    rates = pd.crosstab(df["_bin"], df[class_col].astype(int), normalize="index") * 100
    rates = rates.reindex(index=labels, columns=[0, 1], fill_value=0)
    n_by_bin = df["_bin"].value_counts().reindex(labels, fill_value=0)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for cls, color, label in [(0, SEABORN_COLORS[0], class_labels[0]), (1, SEABORN_COLORS[1], class_labels[1])]:
        ax.plot(labels, rates[cls], marker="o", markersize=7, linewidth=2.2, color=color, label=label)

    ax.set_ylim(-2, 102)
    label_x = value_label or value_col
    style_axes(ax, f"Classification rate vs. {label_x}", label_x, "Percentage (%)", xrotation=30)
    xticklabels = [f"{lab}\n(n={n_by_bin[lab]})" for lab in labels]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(xticklabels)
    style_legend(ax, loc="center left")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / (filename or f"visual_read_classification_rate_by_{value_col.lower()}.png"), dpi=300)
    plt.close(fig)


def make_classification_breakdown_panel(
    df_preds: pd.DataFrame,
    out_dir: Path,
    filename: str = "visual_read_classification_breakdown.png",
):
    """Single overall bar chart: % of all scans in each of the 4 model/clinician outcome
    combinations, phrased directly as "Model X, Visual read Y" rather than TP/TN/FP/FN -
    the clinical visual read isn't itself ground truth, so naming outcomes as model
    "errors" bakes in an assumption the whole discordant-case analysis is questioning.
    Not binned by any quantitative variable - just the overall composition of this run's
    results, for a quick at-a-glance summary."""
    df = df_preds[["y", "pred"]].copy()
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df = df.dropna(subset=["y", "pred"])
    if df.empty:
        return

    y_int = df["y"].astype(int)
    pred_int = df["pred"].astype(int)
    categories = [CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_int, pred_int)]
    n_total = len(df)

    order = ["True Positive", "True Negative", "False Negative", "False Positive"]
    display_labels = {c: confusion_display_label(c, multiline=True) for c in order}
    counts = pd.Series(categories).value_counts().reindex(order, fill_value=0)
    pct = counts / n_total * 100

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [CONFUSION_CATEGORY_PALETTE[c] for c in order]
    bars = ax.bar([display_labels[c] for c in order], pct.to_numpy(), color=colors)
    for bar, category in zip(bars, order):
        ax.annotate(
            f"{pct[category]:.1f}%\n(n={int(counts[category])})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", fontsize=TICK_SIZE,
        )

    ax.set_ylim(0, max(float(pct.max()) * 1.25, 10))
    style_axes(ax, f"Model and visual read (n={n_total})", "", "Percentage (%)", xrotation=0)

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def make_classification_breakdown_violin_panel(
    df_preds: pd.DataFrame,
    out_dir: Path,
    decision_threshold: float | None = None,
    filename: str = "visual_read_classification_breakdown_violin.png",
):
    """Predicted-probability distribution for all 4 model/clinician outcome combinations
    (not just the 2 discordant ones), phrased as "Model X, Visual read Y" rather than
    TP/TN/FP/FN (see make_classification_breakdown_panel) - one violin per category, same
    order/colors as that bar chart for visual consistency."""
    df = df_preds[["y", "pred", "prob"]].copy()
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df["prob"] = pd.to_numeric(df["prob"], errors="coerce")
    df = df.dropna(subset=["y", "pred", "prob"])
    if df.empty:
        return

    y_int = df["y"].astype(int)
    pred_int = df["pred"].astype(int)
    df["_category"] = [CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_int, pred_int)]

    order = ["True Positive", "True Negative", "False Negative", "False Positive"]
    display_labels = {c: confusion_display_label(c, multiline=True) for c in order}
    order = [c for c in order if (df["_category"] == c).sum() >= 1]
    if not order:
        return
    plot_df = df[df["_category"].isin(order)]

    fig, ax = plt.subplots(figsize=(9.5, 6))
    sns.violinplot(
        data=plot_df, x="_category", y="prob", order=order, ax=ax,
        hue="_category", hue_order=order, palette=CONFUSION_CATEGORY_PALETTE, legend=False,
        inner="box", cut=0, saturation=1.0,
    )
    sns.stripplot(
        data=plot_df, x="_category", y="prob", order=order, ax=ax,
        color="black", size=4, alpha=0.5, jitter=0.15, linewidth=0,
    )
    if decision_threshold is not None:
        ax.axhline(decision_threshold, color="black", linestyle="--", linewidth=1.4,
                   label=f"Decision threshold = {decision_threshold:.3f}")
        style_legend(ax, loc="upper center")

    counts = plot_df["_category"].value_counts()
    xticklabels = [f"{display_labels[c]}\n(n={int(counts.get(c, 0))})" for c in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(xticklabels)
    ax.set_ylim(-0.02, 1.02)
    style_axes(ax, "Model probability by model and visual read", "", "Model probability")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)


def make_discordant_probability_violin_panel(
    df_preds: pd.DataFrame,
    out_dir: Path,
    decision_threshold: float | None = None,
    filename: str = "visual_read_discordant_probability_violin.png",
):
    """Predicted-probability distribution among discordant cases only (False Negatives:
    model=0/human=1, and False Positives: model=1/human=0), as a violin+stripplot - shows
    whether misses cluster near the decision threshold (borderline) or sit confidently on
    the wrong side (a more striking model/rater disagreement), without the much larger
    correctly-classified majority diluting the view the way the full-population
    probability-by-class panel does."""
    df = df_preds[["y", "pred", "prob"]].copy()
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce")
    df["prob"] = pd.to_numeric(df["prob"], errors="coerce")
    df = df.dropna(subset=["y", "pred", "prob"])
    if df.empty:
        return

    y_int = df["y"].astype(int)
    pred_int = df["pred"].astype(int)
    df["_category"] = [CONFUSION_CATEGORY_LABELS[(t, p)] for t, p in zip(y_int, pred_int)]

    order = [c for c in ["False Negative", "False Positive"] if (df["_category"] == c).sum() >= 1]
    if not order:
        return
    plot_df = df[df["_category"].isin(order)]

    fig, ax = plt.subplots(figsize=(6.5, 6))
    sns.violinplot(
        data=plot_df, x="_category", y="prob", order=order, ax=ax,
        color=SEABORN_COLORS[0], inner="box", cut=0,
    )
    sns.stripplot(
        data=plot_df, x="_category", y="prob", order=order, ax=ax,
        color=SEABORN_COLORS[5], size=5, alpha=0.85, jitter=0.12, linewidth=0,
    )
    if decision_threshold is not None:
        ax.axhline(decision_threshold, color="black", linestyle="--", linewidth=1.4,
                   label=f"Decision threshold = {decision_threshold:.3f}")
        style_legend(ax, loc="upper center")

    counts = plot_df["_category"].value_counts()
    xticklabels = [f"{confusion_display_label(c, multiline=True)}\n(n={counts.get(c, 0)})" for c in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(xticklabels)
    ax.set_ylim(-0.02, 1.02)
    style_axes(ax, "Predicted probability among discordant cases", "", "Predicted probability")

    finalize_figure(fig, rect=(0.0, 0.0, 0.99, 0.99))
    save_figure(fig, out_dir / filename, dpi=300)
    plt.close(fig)

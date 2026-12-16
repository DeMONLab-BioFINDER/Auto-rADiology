"""Figure style shared by the analysis scripts: colours, font sizes, axes / legend styling, saving, and the
wording of labels (Model + / Read -, set names in titles)."""
import re
from pathlib import Path

import pandas as pd
import seaborn as sns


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


FIGURE_SET_LABEL = ""  # data set named in figure titles ("held-out test" / "AVID"); set once per script


def set_figure_set(out_dir, dataset: str) -> str:
    """Name the data set for figure titles from where the figures go: <run>/analysis/<set>/... with a set other than
    test = external set (older layout: <run>/validation/figures_<set>)."""
    global FIGURE_SET_LABEL
    parts = Path(out_dir).parts
    idx = [i for i, p in enumerate(parts[:-1]) if p == "analysis"]
    external = parts[idx[-1] + 1] != "test" if idx else "validation" in parts
    FIGURE_SET_LABEL = external_name(dataset) if external else "held-out test"
    return FIGURE_SET_LABEL


def with_set(title: str) -> str:
    """Figure title plus the data set, e.g. "Calibration, held-out test"."""
    return f"{title}, {FIGURE_SET_LABEL}" if FIGURE_SET_LABEL else title


def external_name(ext_dataset: str) -> str:
    """Display name of an external set from its run_val.py dataset name: AVID_unseen -> AVID, OASIS_unseen -> OASIS."""
    return ext_dataset.removesuffix("_unseen")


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


# Subgroup figures show disagreement, not sensitivity/specificity: the visual read is the
# reference, not the truth, so "Model − / Visual read + in 52% of A4's read-positive scans"
# reads more directly than "sensitivity 48%". metric -> (disagreeing category, the read group
# it is counted in). Same numbers: disagreement = 1 − sensitivity (or 1 − specificity).
SUBGROUP_DISAGREEMENT = {
    "sensitivity": ("False Negative", "Read + scans"),
    "specificity": ("False Positive", "Read − scans"),
}

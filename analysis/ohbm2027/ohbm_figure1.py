#!/usr/bin/env python3
"""OHBM abstract, Figure 1: how well the model reproduces the visual read, and where it differs from the
meta-temporal SUVR cut-off.

Held-out test set only by default (AVID optional, --sets test avid, until it is clear AVID can go in the abstract).
Same style as the other analysis figures (seaborn whitegrid, CUSTOM_PALETTE, the ROC / confusion-matrix
panel and the agreement-vs-cut-off plot with its checkmark legend), at panel-sized fonts.
Laid out like that figure: A confusion matrix (the model's calls), B ROC curves of the model and of the region's
SUVR (threshold-free comparison), C agreement panel underneath.
  C  Agreement by meta-temporal SUVR level (with AVID: C test, D AVID): three lines, as in the lab's amyloid
     visual-read figure (Vogel lab, PALS application Fig. 1C): model vs cut-off, read vs cut-off, model vs read
     (cut-off = CenTauR CTRz 2 = meta-temporal SUVR 1.34), over grey bars of the share of scans per bin.
     Bins at CenTauRz 0, 1, 2, 3 (Meta Temporal SUVR < 1.19, 1.19-1.26, 1.26-1.34, 1.34-1.42, >= 1.42): the two
     middle bins are the borderline band of the text, with the cut point between them; tick labels in SUVR only. --region Universal (or another CenTauR
     region) draws the same figure with that region's SUVR and CTRz-2 cut-off. The test of model vs cut point (exact McNemar, Meta Temporal only) is
     in the prespecified borderline band CenTauRz 1-3 (SUVR 1.264-1.419; sensitivity: cut point +/-4%), saved in
     figure1_borderline_test.csv (for the text, not drawn).
  D  Disagreements by region (--no_disagreements leaves it out): SUVR median [IQR] in each CenTauR ROI for
     Model − / Read −, Model − / Read + and Model + / Read + scans, each ROI's CenTauRz-2 cut point dashed, and each
     group's n in its colour. Held-out test and external set side by side (both
     are loaded, whichever --sets draws); Model + / Read − is left out (2-3 scans). Descriptive: the tests are in
     analyze_subgroup_performance_visual_read.py.
  E  Read + scans by amyloid status (with D): each read-positive scan a dot at its Meta Temporal SUVR, one row per
     amyloid status, coloured by the model call; each row label says how many the model called negative.
     Descriptive; the equal-SUVR test is analyze_errors_at_same_suvr.py.

OHBM limits: at most 1000 px per side and 2 MB. Drawn large and shrunk to 1000 px wide with a Lanczos filter,
so lines and text stay sharp.

Usage:
    python analysis/ohbm2027/ohbm_figure1.py <final_run_dir> --demo_csv ../data/demo.csv \\
        --ext_demo_csv ../data/demo_AVID_unseen.csv
    (--sets avid: the same figure for the external set --ext_dataset, e.g. figure1_avid.png / figure1_oasis.png;
     --sets test avid: both, figure1_with_<ext>.png)
Outputs (<run_dir>/analysis/<set>/ohbm2027/, no IDs; with --sets avid, the external set's folder): figure1[_avid].png, <figure>_numbers.csv, <figure>_borderline_test.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.default"] = "regular"  # subscript z in CenTauR$_z$ in the same upright font as the label text
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve
from statsmodels.stats.contingency_tables import mcnemar

from analysis.common.centaur import CENTAUR_FTP_CTRZ2_SUVR, CENTAUR_FTP_EQUATIONS
from analysis.common.paths import analysis_dir, find_demo_csv, resolve_path, set_folder
from analysis.common.stats import wilson_interval
from analysis.common.style import CONFUSION_CATEGORY_PALETTE, CUSTOM_PALETTE, external_name
from analysis.performance.regress_model_output_visual_read import find_ext_demo

# set in main() from --region: the SUVR column, its CTRz-2 cut-off and the bins (from the test set's distribution)
REGION, CUTOFF = "MetaTemporal", CENTAUR_FTP_CTRZ2_SUVR["MetaTemporal"]
# Panel C bins: edges at CenTauRz 0, 1, 2, 3 (converted to the region's SUVR with the published FTP equation), so the
# two middle bins are the borderline band (CenTauRz 1-3) used in the text and the cut point (CenTauRz 2) lies between
# them. Set in main() for --region; each bin = (lo, hi, SUVR label, CenTauRz label).
BIN_EDGES_CTRZ = (0.0, 1.0, 2.0, 3.0)
BINS: list = []
CTRZ_AXIS = "top"  # set in main() from --ctrz_axis
# CenTauR ROI names as written in Karagianni et al. 2026 (J Nucl Med)
REGION_NAMES = {"MetaTemporal": "Meta Temporal", "Universal": "Universal", "TemporoParietal": "Temporo-Parietal",
                "MesialTemporal": "Mesial Temporal", "Frontal": "Frontal"}
# Borderline band for the model-vs-cut-point McNemar test (Meta Temporal only), prespecified on 5 Dec 2026 before
# it was run (Notion: "Prespecified borderline tau band"): CenTauRz 1 to 3 inclusive = within 1 SD of the cut point
# (CenTauRz is SDs above amyloid-negative CU; Villemagne 2023), converted to SUVR with the published FTP equation.
# Sensitivity band: cut point +/- 4% = +/- 2 flortaucipir test-retest SDs (SD of % change ~2%, Devous 2018 JNM).
# Replaces the earlier 1.3-1.5 range (picked 20 Nov 2026 after some data had been seen; exploratory only).
BORDERLINE_CTRZ = (1.0, 3.0)
TEST_RETEST_BAND = 0.04
# --plain_legend: a one-line legend under the figure instead of the checkmark table (which covers the bars)
PLAIN_LEGEND = False
PLAIN_LABELS = {"model vs read": "Model vs visual read", "cut-off vs read": "SUVR threshold vs visual read",
                "model vs cut-off": "Model vs SUVR threshold"}
SETS = {"test": "Held-out test", "avid": "External"}  # "avid" = the external set (--ext_dataset), whichever it is
EXT = "AVID"
TITLE, LABEL, TICK, LEGEND = 12, 11, 9.5, 9.5  # the common/style.py sizes, scaled down to fit three panels
WIDTH_PX = 1000


def cutoff_name() -> str:
    """One name for the SUVR cut-off everywhere in the figure (ROC legend, panel C legend). Just the region's SUVR:
    the x-axis of panel C gives the cut-off value (1.34 = CTRz 2)."""
    return f"{REGION_NAMES.get(REGION, REGION)} SUVR threshold"


def style(ax, title: str, xlabel: str, ylabel: str):
    """common.style.style_axes at panel-sized fonts."""
    ax.set_title(title, fontsize=TITLE, pad=10)
    ax.set_xlabel(xlabel, fontsize=LABEL)
    ax.set_ylabel(ylabel, fontsize=LABEL)
    ax.tick_params(labelsize=TICK)
    ax.grid(alpha=0.28)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--dataset", default="Gothenburg")
    p.add_argument("--ext_dataset", default="AVID_unseen")
    p.add_argument("--demo_csv", default=None)
    p.add_argument("--ext_demo_csv", default=None)
    p.add_argument("--sets", nargs="+", default=["test"], choices=list(SETS),
                   help="test (default; figure1.png), avid (the same figure for AVID: figure1_avid.png), "
                        "or test avid (both: figure1_with_avid.png).")
    p.add_argument("--bins", default="ctrz", choices=["ctrz", "suvr"],
                   help="Panel C bins: CenTauRz 0-3 edges (default) or the earlier fixed SUVR bins "
                        "(< 1.2, 1.2-1.3, 1.3-1.4, 1.4-1.6, >= 1.6); saved with _suvrbins in the name.")
    p.add_argument("--ctrz_axis", default="top", choices=["top", "bottom", "none"],
                   help="Where panel C shows CenTauRz: second x-axis on top (default), in brackets under each SUVR "
                        "range (bottom; saved with _ctrzbottom), or not at all.")
    p.add_argument("--region", default="MetaTemporal", choices=list(REGION_NAMES),
                   help="SUVR region for panel C (default meta-temporal; e.g. Universal -> figure1_universal.png).")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--no_disagreements", action="store_true",
                   help="Leave out panel D (regional SUVR and amyloid of the disagreements; drawn for the held-out "
                        "test set and the external set side by side, whichever can be loaded).")
    p.add_argument("--plain_legend", action="store_true",
                   help="One-line legend under the figure instead of the checkmark table in panel C "
                        "(saved as <figure>_plain.png, so the default version is kept).")
    return p.parse_args()


def load(run: Path, which: str, args) -> pd.DataFrame:
    if which == "test":
        f = run / "evaluation" / args.dataset / f"Eval_{args.dataset}_results.csv"
        demo_path = resolve_path(args.demo_csv, find_demo_csv)
    else:
        hits = sorted((run / "validation").glob(f"External_validation_{args.ext_dataset}__*_zeroshot_results.csv"))
        f = hits[0] if hits else run / "validation" / "missing"
        demo_path = resolve_path(args.ext_demo_csv, lambda: find_ext_demo(args.ext_dataset))
    if demo_path is None or not f.exists():
        raise SystemExit(f"Missing predictions ({f}) or demographics for the {which} set")
    d = pd.read_csv(f)[["ID_ind", "y", "pred", "prob"]]
    demo = pd.read_csv(demo_path)
    # all CenTauR ROIs and amyloid status come along for panel D; "suvr" = the --region column used everywhere else
    keep = ["ID"] + [c for c in list(REGION_NAMES) + ["amyloid_status"] if c in demo.columns]
    demo = demo[keep].assign(suvr=demo[REGION])
    d = d.merge(demo, left_on="ID_ind", right_on="ID", how="left")
    d["suvr"] = pd.to_numeric(d["suvr"], errors="coerce")
    d = d.dropna(subset=["suvr"])
    d["rule"] = (d["suvr"] > CUTOFF).astype(int)
    return d


def mcnemar_p(b: pd.DataFrame) -> float:
    """Exact McNemar test, model vs cut-off on the same scans (only scans where exactly one agrees with the read count)."""
    m, r = b["pred"] == b["y"], b["rule"] == b["y"]
    table = [[int((m & r).sum()), int((m & ~r).sum())], [int((~m & r).sum()), int((~m & ~r).sum())]]
    return 1.0 if table[0][1] + table[1][0] == 0 else float(mcnemar(table, exact=True).pvalue)


def agreement(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi, label, _ in BINS:
        b = d[(d["suvr"] >= lo) & (d["suvr"] < hi)]
        for pair, a, c in [("model vs read", b["pred"], b["y"]), ("cut-off vs read", b["rule"], b["y"]),
                           ("model vs cut-off", b["pred"], b["rule"])]:
            k, n = int((a == c).sum()), len(b)
            lo_ci, hi_ci = wilson_interval(k, n)
            rows.append({"bin": label, "pair": pair, "n": n, "n_read_pos": int(b["y"].sum()),
                         "agree": k / n if n else np.nan, "lo": lo_ci, "hi": hi_ci})
    return pd.DataFrame(rows)


def panel_roc(ax, data: dict):
    d = data[next(iter(data))]  # the first set (test, or AVID when drawn on its own)
    # curves: the model's probability and the region's continuous SUVR, each swept over every cut-off
    # (threshold-free comparison; pink like the cut-off line in C). Points: the two fixed cut-offs actually used
    # (model 0.5, SUVR CTRz 2), each one point on its own curve
    neg, pos = d["y"] == 0, d["y"] == 1
    region = REGION_NAMES.get(REGION, REGION)
    for score, call, colour, name, point in [("prob", "pred", CUSTOM_PALETTE[0], "Model", "Model, threshold 0.5"),
                                             ("suvr", "rule", CUSTOM_PALETTE[1], f"{region} SUVR",
                                              f"SUVR threshold {CUTOFF:.2f} (CenTauR$_z$ 2)")]:
        fpr, tpr, _ = roc_curve(d["y"], d[score])
        ax.plot(fpr, tpr, color=colour, linewidth=2.2, label=f"{name} (AUC = {roc_auc_score(d['y'], d[score]):.2f})")
        ax.plot(d.loc[neg, call].mean(), d.loc[pos, call].mean(), ls="None", marker="o", ms=8, color=colour,
                mec="white", mew=1.3, zorder=5, label=point)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, alpha=0.6)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    style(ax, "ROC curves", "Disagreement with Read −", "Agreement with Read +")
    ax.legend(loc="lower right", fontsize=LEGEND, frameon=True, fancybox=True, framealpha=0.9, edgecolor="0.75")


def panel_confusion(ax, d: pd.DataFrame, title: str):
    cm = pd.crosstab(d["y"], d["pred"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=LABEL + 2,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    # cohort size and agreement with the read in the title, as the lab's abstract figures name N in each panel
    kappa = cohen_kappa_score(d["y"], d["pred"])
    style(ax, f"{title}\nn = {len(d)}, κ = {kappa:.2f}", "Model", "Visual read")
    ax.grid(False)


def checkmark_table(ax):
    """Legend as in the lab's amyloid figure (PALS application Fig. 1C): one column per line (its swatch on top),
    one row per rater, a checkmark where that line compares that rater, dashed dividers between the columns.
    Drawn inside the panel, bottom left: at low tau every line sits near 100%, so nothing is covered."""
    lines = [CUSTOM_PALETTE[5], CUSTOM_PALETTE[1], CUSTOM_PALETTE[3]]  # model vs cut-off, read vs cut-off, model vs read
    # "SUVR cut point" without the region: the x-axis names it, and the full name runs into the checkmarks
    raters = [("Model", (True, False, True)), ("SUVR threshold", (True, True, False)), ("Visual read", (False, True, True))]
    x0, y0, w, h = 0.03, 0.05, 0.44, 0.44  # right edge stays left of the cut-off bin's points
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.015", transform=ax.transAxes,
                                facecolor="white", edgecolor="0.75", lw=1, zorder=10, clip_on=False))
    T = dict(transform=ax.transAxes, zorder=11)
    row_h = h / 5.2
    ax.text(x0 + 0.02, y0 + h - row_h * 0.6, "Agreement between", va="center", fontsize=TICK, **T)
    cols = [x0 + w * f for f in (0.68, 0.8, 0.92)]
    y_sw = y0 + h - row_h * 1.5
    for cx, colour in zip(cols, lines):
        ax.add_line(Line2D([cx - 0.022, cx + 0.022], [y_sw, y_sw], color=colour, lw=2, **T))
        ax.add_line(Line2D([cx], [y_sw], color=colour, marker="o", ms=4.5, ls="None", **T))
    for xd in [(cols[0] + cols[1]) / 2, (cols[1] + cols[2]) / 2]:  # dashed column dividers
        ax.add_line(Line2D([xd, xd], [y0 + row_h * 0.3, y_sw - row_h * 0.45], color="0.2", lw=0.9, ls=(0, (3, 2)), **T))
    for k, (name, flags) in enumerate(raters):
        y = y_sw - row_h * (k + 1.1)
        ax.text(x0 + 0.02, y, name, va="center", fontsize=TICK, **T)
        for cx, flag in zip(cols, flags):
            if flag:
                sx, sy = 0.008, 0.024  # same shape and colour as common.panels._draw_checkmark
                ax.add_line(Line2D([cx - sx, cx - sx * 0.25, cx + sx * 1.2], [y, y - sy * 0.9, y + sy], color="#2E8B45",
                                   lw=2.0, solid_capstyle="round", solid_joinstyle="round", **T))


def panel_agreement(ax, rows: pd.DataFrame, d: pd.DataFrame, title: str, legend: bool = True):
    labels = [b[2] for b in BINS]
    x = np.arange(len(BINS))
    n = rows[rows["pair"] == "model vs read"].set_index("bin").reindex(labels)["n"]
    ax2 = ax.twinx()  # background: share of scans per bin, as in the original agreement-vs-cut-off plots
    ax2.bar(x, (n / n.sum() * 100).to_numpy(), color="0.85", width=0.65, zorder=1)
    ax2.set_ylim(0, max(50, float(np.ceil((n / n.sum() * 100).max() / 10) * 10)))  # fixed 0-50% unless a bin is bigger
    ax2.set_ylabel("Percentage of scans (%)", fontsize=LABEL, color="0.6")
    ax2.tick_params(axis="y", labelsize=TICK, color="0.6", labelcolor="0.6")
    ax2.spines["right"].set_color("0.6")
    ax2.grid(False)
    for pair, colour in [("model vs cut-off", CUSTOM_PALETTE[5]), ("cut-off vs read", CUSTOM_PALETTE[1]),
                         ("model vs read", CUSTOM_PALETTE[3])]:
        r = rows[rows["pair"] == pair].set_index("bin").reindex(labels)
        ax.plot(x, 100 * r["agree"].to_numpy(), marker="o", markersize=6, linewidth=2.2, color=colour, zorder=3,
                label=PLAIN_LABELS[pair])
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    # SUVR ranges along the bottom; the same bins in CenTauRz along the top (Jake, 7 Dec: CenTauRz as a second
    # x-axis), so the borderline band (CenTauRz 1-3, the two middle bins) can be read off directly
    xlabel = f"{REGION_NAMES.get(REGION, REGION)} SUVR (threshold {CUTOFF:.2f} = CenTauR$_z$ 2)"
    if CTRZ_AXIS == "bottom":  # CenTauRz under each SUVR range, in brackets
        ax.set_xticks(x, [f"{b[2]}\n({b[3]})" for b in BINS])
        xlabel = f"{REGION_NAMES.get(REGION, REGION)} SUVR (CenTauR$_z$); threshold {CUTOFF:.2f} = CenTauR$_z$ 2"
    else:
        ax.set_xticks(x, labels)
    if CTRZ_AXIS == "top":
        top = ax.secondary_xaxis("top")
        top.set_xticks(x, [b[3] for b in BINS])
        top.tick_params(labelsize=TICK, length=0, pad=2)
        top.set_xlabel("CenTauR$_z$", fontsize=LABEL - 1, labelpad=4)
    ax.set_ylim(0, 102)  # full 0-100% axis (not zoomed); the legend box sits bottom left, below every line
    style(ax, title, xlabel, "Agreement (%)")
    if CTRZ_AXIS == "top":
        ax.set_title(title, fontsize=TITLE, pad=34)  # above the CenTauRz axis
        ax._letter_raise = 26  # panel letter level with the raised title
    if legend and not PLAIN_LEGEND:
        checkmark_table(ax)


# Panel D: the three groups with a positive read or a concordant call, in the colours of the other discordance
# figures (common.style.CONFUSION_CATEGORY_PALETTE); (read, call) -> label. Model + / Read − is left out (2-3 scans).
D_GROUPS = [((0, 0), "True Negative", "Model − / Read −"), ((1, 0), "False Negative", "Model − / Read +"),
            ((1, 1), "True Positive", "Model + / Read +")]
D_ROIS = ["MesialTemporal", "MetaTemporal", "TemporoParietal", "Frontal", "Universal"]  # early-Braak to global


def panel_disagreements(ax, d: pd.DataFrame, title: str, legend: bool):
    """Panel D: SUVR median (dot) and IQR (whisker) per CenTauR ROI for concordant negative, read-positive scans
    the model called negative, and concordant positive scans; each ROI's CTRz-2 cut point as a short dashed line.
    Amyloid-positive counts of the two read-positive groups in a box (the claim in the text; descriptive here)."""
    rois = [r for r in D_ROIS if r in d.columns]
    offsets = np.linspace(-0.24, 0.24, len(D_GROUPS))
    for (read, call), cat, label in D_GROUPS:
        g = d[(d["y"] == read) & (d["pred"] == call)]
        off = offsets[[c for _, c, _ in D_GROUPS].index(cat)]
        for i, roi in enumerate(rois):
            v = pd.to_numeric(g[roi], errors="coerce").dropna()
            if v.empty:
                continue
            ax.vlines(i + off, v.quantile(0.25), v.quantile(0.75), color=CONFUSION_CATEGORY_PALETTE[cat], lw=2.2, zorder=2)
            ax.plot(i + off, v.median(), "o", ms=8, color=CONFUSION_CATEGORY_PALETTE[cat], mec="white", mew=0.9,
                    zorder=3, label=label if i == 0 else None)
    for i, roi in enumerate(rois):  # light grey, behind the dots
        ax.hlines(CENTAUR_FTP_CTRZ2_SUVR[roi], i - 0.4, i + 0.4, color="0.55", ls="--", lw=1.2, zorder=1,
                  label="Threshold (CenTauR$_z$ 2)" if i == 0 else None)
    ax.set_xticks(range(len(rois)), [REGION_NAMES[r] for r in rois], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.55, len(rois) - 0.45)
    style(ax, title, "", "SUVR, median [IQR]")
    ax.tick_params(labelsize=TICK + 0.5)
    ax.grid(axis="x", visible=False)
    # group sizes, one line per group in the group's colour (the legend says which colour is which group)
    for k, ((read, call), cat, _) in enumerate(D_GROUPS):
        n = int(((d["y"] == read) & (d["pred"] == call)).sum())
        ax.text(0.03, 0.97 - 0.065 * k, f"n = {n}", transform=ax.transAxes, va="top", ha="left", fontsize=TICK,
                color=CONFUSION_CATEGORY_PALETTE[cat], fontweight="bold", zorder=5)
    if legend:  # one legend for the pair, inside the last panel's top right (headroom set in main())
        ax.legend(loc="upper right", fontsize=LEGEND - 1, frameon=True, framealpha=0.9, edgecolor="0.75",
                  handlelength=1.6, handletextpad=0.4, borderpad=0.4, labelspacing=0.3)


def panel_amyloid(ax, d: pd.DataFrame, title: str, legend: bool = False):
    """Panel E: every read-positive scan as a dot at its Meta Temporal SUVR, one row per amyloid status, coloured by
    the model's call (orange negative, green positive: the panel D colours, named in the legend). The row labels give how many of that
    row the model called negative, so the result ("amyloid-negative read + scans are mostly called negative, also
    where amyloid-positive ones at the same SUVR are called positive") reads off without the test. Descriptive; the
    equal-SUVR test is analyze_errors_at_same_suvr.py."""
    amy = pd.to_numeric(d.get("amyloid_status"), errors="coerce")
    pos = d[(d["y"] == 1) & amy.notna()].assign(amy=amy)
    rng = np.random.default_rng(0)
    for row, status, name in [(1, 0, "Amyloid −"), (0, 1, "Amyloid +")]:
        g = pos[pos["amy"] == status]
        for call, cat in [(1, "True Positive"), (0, "False Negative")]:  # orange on top
            s = g[g["pred"] == call]
            # labelled once (first row drawn) with panel D's group names, so the legend explains the colours
            lab = {1: "Model + / Read +", 0: "Model − / Read +"}[call] if row == 1 else None
            ax.scatter(s["MetaTemporal"], row + rng.uniform(-0.18, 0.18, len(s)), s=30, color=CONFUSION_CATEGORY_PALETTE[cat],
                       edgecolor="white", linewidth=0.5, alpha=0.9, zorder=3 if call == 0 else 2, label=lab)
        # row label inside the panel, just above its dots: the group and how many the model called negative
        ax.text(0.01, row + 0.24, f"{name}: {int((g['pred'] == 0).sum())} of {len(g)} called negative by the model",
                transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=TICK + 0.5, fontweight="bold",
                color="0.25", zorder=4, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    thr = CENTAUR_FTP_CTRZ2_SUVR["MetaTemporal"]
    ax.axvline(thr, color="0.55", ls="--", lw=1.2, zorder=1, label=f"SUVR threshold ({thr:.2f})")
    if legend:  # inside the external panel, top right, above the "Amyloid -" label: dot colours + threshold, one row
        h, l = ax.get_legend_handles_labels()
        order = [l.index(x) for x in ["Model − / Read +", "Model + / Read +"] if x in l] + \
                [i for i, x in enumerate(l) if x.startswith("SUVR")]
        ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper right", ncol=3, fontsize=LEGEND - 1,
                  frameon=True, framealpha=0.9, edgecolor="0.75", handlelength=1.5, handletextpad=0.4,
                  columnspacing=1.0, borderpad=0.4)
    ax.set_yticks([])
    ax.set_ylim(-0.36, 1.82)  # room above the "Amyloid -" label for the legend
    style(ax, title, "Meta Temporal SUVR", "")
    ax.tick_params(labelsize=TICK + 0.5)
    ax.grid(axis="y", visible=False)


def ctrz_to_suvr(z: float, region: str) -> float:
    """SUVR for a CenTauRz value with the published flortaucipir equation (CTRz = slope * SUVR - intercept)."""
    slope, intercept = CENTAUR_FTP_EQUATIONS[region]
    return (z + intercept) / slope


# --bins suvr: the fixed SUVR bins used until 5 Dec 2026 (< 1.2, 1.2-1.3, 1.3-1.4, 1.4-1.6, >= 1.6; every bin >= 29
# test scans, the threshold bin 1.3-1.4 on its own), for comparison with the CenTauRz bins
BIN_EDGES_SUVR = (1.2, 1.3, 1.4, 1.6)


def suvr_to_ctrz(s: float, region: str) -> float:
    slope, intercept = CENTAUR_FTP_EQUATIONS[region]
    return slope * s - intercept


def make_bins(region: str, scheme: str = "ctrz") -> list:
    """Bins (lo, hi, SUVR label, CenTauRz label): edges at CenTauRz 0, 1, 2, 3 for this region (default), or the
    old fixed SUVR edges (--bins suvr; CenTauRz labels to one decimal)."""
    if scheme == "suvr":
        e = list(BIN_EDGES_SUVR)
        z = [f"{suvr_to_ctrz(v, region):.1f}" for v in e]
        bins = [(-np.inf, e[0], f"< {e[0]:.1f}", f"< {z[0]}")]
        bins += [(e[i], e[i + 1], f"{e[i]:.1f}–{e[i + 1]:.1f}", f"{z[i]}–{z[i + 1]}") for i in range(len(e) - 1)]
        bins.append((e[-1], np.inf, f"≥ {e[-1]:.1f}", f"≥ {z[-1]}"))
        return bins
    e = [ctrz_to_suvr(z, region) for z in BIN_EDGES_CTRZ]
    z = [f"{v:g}" for v in BIN_EDGES_CTRZ]
    bins = [(-np.inf, e[0], f"< {e[0]:.2f}", f"< {z[0]}")]
    bins += [(e[i], e[i + 1], f"{e[i]:.2f}–{e[i + 1]:.2f}", f"{z[i]}–{z[i + 1]}") for i in range(len(e) - 1)]
    bins.append((e[-1], np.inf, f"≥ {e[-1]:.2f}", f"≥ {z[-1]}"))
    return bins


def borderline_tests(d: pd.DataFrame) -> list[dict]:
    """Agreement with the read, model vs cut point, in the prespecified borderline band (primary) and the
    test-retest band (sensitivity); exact McNemar on the same scans. Both ends inclusive."""
    bands = [("primary: CenTauRz 1-3", ctrz_to_suvr(BORDERLINE_CTRZ[0], REGION), ctrz_to_suvr(BORDERLINE_CTRZ[1], REGION)),
             ("sensitivity: cut point +/-4% (test-retest)", CUTOFF * (1 - TEST_RETEST_BAND), CUTOFF * (1 + TEST_RETEST_BAND))]
    out = []
    for band, lo, hi in bands:
        b = d[(d["suvr"] >= lo) & (d["suvr"] <= hi)]
        out.append({"band": band, "suvr_lo": round(lo, 4), "suvr_hi": round(hi, 4), "n": len(b),
                    "n_read_pos": int(b["y"].sum()), "model": (b["pred"] == b["y"]).mean() if len(b) else np.nan,
                    "cutoff": (b["rule"] == b["y"]).mean() if len(b) else np.nan, "mcnemar_p": mcnemar_p(b)})
    return out


def main():
    args = parse_args()
    run = Path(args.run_dir).resolve()
    out = Path(args.out_dir) if args.out_dir else analysis_dir(run, "test" if "avid" not in args.sets else set_folder(args.ext_dataset), "ohbm2027")
    out.mkdir(parents=True, exist_ok=True)
    global REGION, CUTOFF, EXT, PLAIN_LEGEND
    PLAIN_LEGEND = args.plain_legend
    EXT = external_name(args.ext_dataset)  # AVID, OASIS, ...
    REGION, CUTOFF = args.region, CENTAUR_FTP_CTRZ2_SUVR[args.region]
    global BINS
    BINS = make_bins(REGION, args.bins)
    global CTRZ_AXIS
    CTRZ_AXIS = args.ctrz_axis
    data = {which: load(run, which, args) for which in SETS if which in args.sets}
    suffix = "" if REGION == "MetaTemporal" else f"_{REGION.lower()}"
    suffix += ("_suvrbins" if args.bins == "suvr" else "") + ("_ctrzbottom" if args.ctrz_axis == "bottom" else "")
    ext = EXT.lower()
    name = {("test",): f"figure1{suffix}.png", ("avid",): f"figure1{suffix}_{ext}.png"}.get(
        tuple(data), f"figure1{suffix}_with_{ext}.png")
    if PLAIN_LEGEND:
        name = name.replace(".png", "_plain.png")

    # panel D: test and external side by side, loading the set(s) the figure itself does not draw when possible
    d_data = {}
    if not args.no_disagreements:
        for which in SETS:
            try:
                d_data[which] = data[which] if which in data else load(run, which, args)
            except SystemExit as e:
                print(f"Panel D: {which} set not drawn ({e})")

    sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)  # the style of the other analysis figures
    # layout of the amyloid figure: confusion matrix and ROC on top, the agreement panel wide underneath
    bot = 0.15 if PLAIN_LEGEND else 0.1  # room for the "n = " line under the bin labels (and the legend)
    d_cell = e_cell = None
    with_e = bool(d_data) and all("amyloid_status" in d.columns and "MetaTemporal" in d.columns for d in d_data.values())
    if len(data) == 1 and d_data:  # A, B on top; C and D side by side underneath; E (amyloid) across the bottom
        fig = plt.figure(figsize=(13, 12.4 if with_e else 8.6))
        gs = fig.add_gridspec(3 if with_e else 2, 1, height_ratios=[1, 1.05, 0.62][:3 if with_e else 2],
                              hspace=0.5 if with_e else 0.42, left=0.07, right=0.98, top=0.93 if with_e else 0.9,
                              bottom=0.06 if with_e else 0.12)
        top = gs[0].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.35)
        lower = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.2], wspace=0.24)
        bottom, d_cell = [lower[0]], lower[1]
        e_cell = gs[2] if with_e else None
    elif len(data) == 1:
        fig = plt.figure(figsize=(10, 7.6))
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.42, left=0.1, right=0.92, top=0.9, bottom=bot)  # top: room for the two-line panel A title
        top = gs[0].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.35)
        bottom = [gs[1]]
    else:
        rows = 3 if d_data else 2
        fig = plt.figure(figsize=(10, 8.4 if rows == 2 else 12))
        gs = fig.add_gridspec(rows, 1, hspace=0.42, left=0.06, right=0.94, top=0.93, bottom=bot * 0.7)
        top = gs[0].subgridspec(1, 3, width_ratios=[0.85, 0.85, 1.2], wspace=0.4)
        bottom = gs[1].subgridspec(1, 2, wspace=0.38)
        d_cell = gs[2] if d_data else None

    for k, which in enumerate(data):
        set_name = "Held-out test" if which == "test" else {"OASIS": "OASIS-3"}.get(EXT, EXT)  # cohort named in every panel
        title = f"Confusion matrix, {set_name}"
        panel_confusion(fig.add_subplot(top[k]), data[which], title)
    panel_roc(fig.add_subplot(top[len(data)]), data)
    tests, numbers = [], []
    for k, which in enumerate(data):
        ax = fig.add_subplot(bottom[k])
        rows = agreement(data[which])
        set_name = "Held-out test" if which == "test" else {"OASIS": "OASIS-3"}.get(EXT, EXT)
        title = f"Agreement by {REGION_NAMES.get(REGION, REGION)} SUVR, {set_name}"
        panel_agreement(ax, rows, data[which], title, legend=(k == len(data) - 1))
        if REGION == "MetaTemporal":
            tests += [{"set": which, **row} for row in borderline_tests(data[which])]
        numbers.append(rows.assign(set=which))
    if PLAIN_LEGEND:  # under the agreement panel(s), clear of the bars and lines
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=LEGEND, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
    if d_cell is not None:
        cells = d_cell.subgridspec(1, len(d_data), wspace=0.12)
        first = None
        for k, (which, d) in enumerate(d_data.items()):
            ax_d = fig.add_subplot(cells[k], sharey=first)
            set_name = "Held-out test" if which == "test" else {"OASIS": "OASIS-3"}.get(EXT, EXT)
            panel_disagreements(ax_d, d, f"Regional SUVR, {set_name}", legend=(k == len(d_data) - 1))
            if first is None:
                first = ax_d
            else:
                ax_d.set_ylabel("")
                ax_d.tick_params(labelleft=False)
                ax_d.set_label("_noletter")  # one panel letter (D) for the test / external pair
        lo, hi = first.get_ylim()  # shared y-axis, set once both sets are drawn
        first.set_ylim(lo, hi + 0.42 * (hi - lo))  # room above the data for the n lines and the legend
    if e_cell is not None:
        cells = e_cell.subgridspec(1, len(d_data), wspace=0.3)
        first = None
        for k, (which, d) in enumerate(d_data.items()):
            ax_e = fig.add_subplot(cells[k], sharex=first)
            set_name = "Held-out test" if which == "test" else {"OASIS": "OASIS-3"}.get(EXT, EXT)
            panel_amyloid(ax_e, d, f"Read + scans by amyloid status, {set_name}", legend=(k == len(d_data) - 1))
            if first is None:
                first = ax_e
            else:
                ax_e.set_label("_noletter")
    axes = [a for a in fig.axes if a.get_label() not in ("<colorbar>", "_noletter")]
    for ax, letter in zip([a for a in axes if not a.get_ylabel().startswith("Percentage")], "ABCDE"):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-14, 8 + getattr(ax, "_letter_raise", 0)), textcoords="offset points",
                    ha="right", va="bottom", fontsize=LABEL + 2, fontweight="bold")

    big = out / "_figure1_large.png"
    fig.savefig(big, dpi=300, facecolor="white")
    plt.close(fig)
    img = Image.open(big)
    scale = WIDTH_PX / max(img.width, img.height)  # OHBM: at most 1000 px on either side
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    img.save(out / name, optimize=True)
    big.replace(out / f"{Path(name).stem}_hires.png")  # full 300 dpi copy for slides (the small one is the OHBM size)

    stem = Path(name).stem  # numbers saved next to their figure, so the test and AVID runs don't overwrite each other
    pd.concat(numbers).to_csv(out / f"{stem}_numbers.csv", index=False)
    if REGION == "MetaTemporal":
        pd.DataFrame(tests).to_csv(out / f"{stem}_borderline_test.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(pd.concat(numbers).to_string(index=False))
        print("\nPre-specified borderline test (exact McNemar):")
        print(pd.DataFrame(tests).to_string(index=False))
    print(f"\nSaved {out / name} ({img.width} x {img.height} px, {(out / name).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

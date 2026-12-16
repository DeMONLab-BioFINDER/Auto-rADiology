#!/usr/bin/env python3
"""OHBM abstract Figure 2: where the model finds its evidence (group-level occlusion).

  Top row (--tau_mean, Jake's comment, 7 Dec 2026): the average tau-PET image of all read-positive scans, in SUVR
     (mean_read_positive.nii.gz from voxelwise_visual_read.py --ref_mask: each scan divided by its cerebellar grey
     matter mean; group-level, no IDs), at the same slices as the occlusion maps, so a reader new to tau-PET sees
     where the tau is. n from the group_counts.csv next to it.
  Outlines (--centaur_dir): the CenTauR Meta Temporal (solid) and Temporo-Parietal (dashed) ROIs on every row, so
     tau, the model's evidence and the reading-related regions can be compared by eye. (--meta_mask: Meta only.)
  A  Group-average occlusion maps (log-odds; yellow = supports a positive call, blue = supports a negative call; the per-scan
     occlusion colours, OCC_CMAP from occlusion_group_maps.py) for
     Model + / Read + and Model − / Read − scans of the held-out test set, axial slices, with the
     CenTauR meta temporal region outlined only with --meta_mask (no outline by default). From <run>/analysis/<set>/occlusion/group_mean_{TP,FN,TN}.nii.gz
     (occlusion_group_maps.py); one colour scale for all three rows.
  B  (--with_shares, poster version) Share of each scan's positive evidence in the cortex that lies in each CenTauR region (median per group),
     next to the region's share of the cortex volume (black line = what its size alone would give), for the
     held-out test set and the left-out cohort. From <run>/analysis/<set>/occlusion/centaur_shares_by_group.csv. The meta temporal
     and temporoparietal masks overlap, so the shares do not add up to 100%.

Usage:
    python analysis/ohbm2027/ohbm_figure_occlusion.py <final_run_dir> [--ext OASIS] [--meta_mask <data>/masks/Meta_CenTauR.nii.gz]
Saves <run>/analysis/<left-out cohort>/ohbm2027/figure_occlusion.png (1000 px wide; test and the cohort side by side).
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import patheffects
from matplotlib.lines import Line2D
from nilearn import image, plotting
from PIL import Image

from analysis.occlusion.occlusion_group_maps import FADE, OCC_CMAP  # same colours and fade as the per-scan and group occlusion maps
from analysis.common.style import CUSTOM_PALETTE
from analysis.common.paths import analysis_dir

TITLE, LABEL, TICK, LEGEND = 12, 11, 9.5, 9.5  # as ohbm_figure1.py
WIDTH_PX = 1000
CUTS = [-28, -14, 0, 14, 28, 42]  # axial slices (MNI z, mm): temporal lobe up to parietal cortex (Temporoparietal ROI)
GROUPS = [("TP", "Model + / Read +"), ("TN", "Model − / Read −")]
GROUP_COLOURS = {"TP": CUSTOM_PALETTE[1], "FN": CUSTOM_PALETTE[4], "TN": CUSTOM_PALETTE[0]}
# labels: CenTauR ROI names as written in Karagianni et al. 2026 (J Nucl Med); keys = centaur_shares_by_group.csv columns
REGIONS = [("Meta-temporal", "Meta\nTemporal"), ("Temporoparietal", "Temporo-\nParietal"),
           ("Mesial temporal", "Mesial\nTemporal"), ("Frontal", "Frontal"),
           ("Outside CenTauR regions", "Rest of\ncortex")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--meta_mask", default=None,
                   help="CenTauR meta temporal mask (Meta_CenTauR.nii.gz): outline it on the maps. Default: no outline.")
    p.add_argument("--centaur_dir", default=None,
                   help="Folder with Meta_CenTauR.nii.gz and TP_CenTauR.nii.gz: outline both on every row "
                        "(Meta Temporal solid, Temporo-Parietal dashed).")
    p.add_argument("--outlines", nargs="+", default=["meta", "tp"], choices=list(OUTLINE_FILES),
                   help="CenTauR masks outlined on every row (with --centaur_dir): meta, tp, universal "
                        "(default meta tp; e.g. --outlines universal for the whole AD-typical region).")
    p.add_argument("--fda_regions", default=None,
                   help="fda_regions_MNI152NLin2009cAsym.nii.gz (plot_fda_regions.py): outline the approximate FDA "
                        "reading regions (posterolateral temporal, occipital, parietal/precuneus) on the tau row.")
    p.add_argument("--tau_min", type=float, default=None,
                   help="Lowest value coloured in the tau row (default 1.2 SUVR for the mean, 0.1 for the difference); "
                        "lower values show the template.")
    p.add_argument("--tau_mean", default=None,
                   help="mean_read_positive.nii.gz or difference_read_pos_minus_neg.nii.gz (voxelwise_visual_read.py "
                        "with --ref_mask, SUVR): the top row. The difference (Read + minus Read -) is recognised by its "
                        "name and labelled as such; it cancels off-target uptake both groups share.")
    p.add_argument("--ext", default="OASIS", help="Left-out cohort as in the folder names.")
    p.add_argument("--ext_label", default=None, help="Name shown (default: OASIS -> OASIS-3).")
    p.add_argument("--with_shares", action="store_true",
                   help="Add panel B (evidence share per CenTauR region, test + left-out cohort): poster version.")
    p.add_argument("--cuts", type=int, nargs="+", default=None,
                   help=f"Axial slices (MNI z, mm), default {CUTS}. Other slices are saved as "
                        "figure_occlusion_z<slices>.png, so the default figure is kept.")
    return p.parse_args()


def occlusion_dir(run: Path, ext: str | None) -> Path:
    return analysis_dir(run, "test" if ext is None else ext.lower(), "occlusion")   # occlusion_group_maps.py


def load_mask(path: Path, target) -> nib.Nifti1Image:
    m = nib.load(path)
    m = nib.Nifti1Image(np.squeeze(np.asarray(m.dataobj)).astype(np.float32), m.affine)  # CenTauR files are 4D
    return image.resample_to_img(m, target, interpolation="nearest", force_resample=True, copy_header=True)


TAU_CMAP = "inferno"
OUTLINE_STYLES = {"Meta Temporal ROI": "solid", "Temporo-Parietal ROI": "dashed", "Universal ROI": "solid"}
# --outlines: which CenTauR masks to draw (file in --centaur_dir)
OUTLINE_FILES = {"meta": ("Meta Temporal ROI", "Meta_CenTauR.nii.gz"), "tp": ("Temporo-Parietal ROI", "TP_CenTauR.nii.gz"),
                 "universal": ("Universal ROI", "CenTauR.nii.gz")}
# --fda_regions: the regions where uptake makes an FDA (TAUVID) read positive: posterolateral temporal, occipital,
# parietal/precuneus (labels 1-3 of plot_fda_regions.py's map; frontal, anterolateral and mesial temporal alone do
# not). A self-made approximation (the label gives no masks), so it is named "approximate" in the figure and drawn
# on the tau row only; the occlusion rows keep the published CenTauR outlines that panel B reports.
FDA_POSITIVE_LABELS = (1, 2, 3)
FDA_COLOUR = "#4FC3F7"
OUTLINE_COLOUR = "white"  # CenTauR outlines: solid white, visible on the tau colours and the grey template; legend in panel A
FDA_NAME = "Approximate FDA reading regions"


def tau_row(fig, ax, tau_img, bg, brain, outlines: dict, n_tau, fda_outline=None, vmin: float = 1.2,
            diff: bool = False):
    """Top row: average SUVR of the read-positive scans, from --tau_min (default 1.2) up to
    its 99.5th percentile inside the brain, with its own SUVR colour bar."""
    shown = image.resample_to_img(tau_img, bg, interpolation="continuous", force_resample=True, copy_header=True)
    d = np.nan_to_num(shown.get_fdata()) * brain
    shown = nib.Nifti1Image(d.astype(np.float32), shown.affine)
    vmax = float(np.percentile(d[d > 0], 99.5))
    # fades in like the occlusion rows (opacity rises from 0 at vmin / 2 to solid at FADE of the way up the scale),
    # instead of a hard edge at vmin: tau does not stop at a line, and the rows then look alike
    kw = dict(bg_img=bg, display_mode="z", cut_coords=CUTS, axes=ax, cmap=TAU_CMAP, vmin=vmin, vmax=vmax,
              symmetric_cbar=False, threshold=vmin / 2, colorbar=False, black_bg=False, draw_cross=False,
              annotate=False, dim=-0.3, resampling_interpolation="continuous")
    fade = nib.Nifti1Image(np.clip(d, 0, None).astype(np.float32), shown.affine)
    try:
        disp = plotting.plot_stat_map(shown, transparency=fade,
                                      transparency_range=[vmin / 2, vmin + FADE * (vmax - vmin)], **kw)
    except TypeError:  # nilearn < 0.11: no transparency, hard edge at the threshold
        disp = plotting.plot_stat_map(shown, **{**kw, "threshold": vmin})
    if fda_outline is not None:  # where readers look (approximate), instead of the CenTauR outlines
        disp.add_contours(fda_outline, levels=[0.5], colors=FDA_COLOUR, linewidths=1.3)
    else:
        for name, img in outlines.items():
            disp.add_contours(img, levels=[0.5], colors=OUTLINE_COLOUR, linewidths=1.2, linestyles=OUTLINE_STYLES[name])
    label = "Read + > Read −" if diff else "Average\nRead + scan"  # contrast notation, as in fMRI difference maps
    ax.text(-0.01, 0.5, label + ("" if n_tau is None else f"\nn = {n_tau}"), transform=ax.transAxes,
            ha="right", va="center", fontsize=TICK, color="0.1", fontweight="bold")
    pos = ax.get_position()
    cax = fig.add_axes([0.9, pos.y0 + pos.height * 0.12, 0.01, pos.height * 0.76])
    sm = matplotlib.cm.ScalarMappable(cmap=TAU_CMAP, norm=matplotlib.colors.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax, ticks=[vmin, vmax])
    cb.ax.set_yticklabels([f"{vmin:.2f}" if diff else f"{vmin:.1f}", f"{vmax:.2f}" if diff else f"{vmax:.1f}"],
                          fontsize=TICK - 1.5)
    cb.outline.set_visible(False)
    # the bar fades like the map (as the occlusion bars do), on the template's grey
    vals = np.linspace(vmin, vmax, 256)[:, None]
    rgba = matplotlib.colormaps[TAU_CMAP](matplotlib.colors.Normalize(vmin, vmax)(vals))
    lo, hi = vmin / 2, vmin + FADE * (vmax - vmin)
    rgba[..., 3] = np.clip((vals - lo) / (hi - lo), 0, 1)
    cax.imshow(np.full((256, 1, 3), 0.75), aspect="auto", origin="lower", extent=[0, 1, vmin, vmax], zorder=2)
    cax.imshow(rgba, aspect="auto", origin="lower", extent=[0, 1, vmin, vmax], zorder=3)
    fig.text(0.985, pos.y0 + pos.height / 2, "SUVR difference" if diff else "SUVR", rotation=90, ha="center", va="center", fontsize=TICK - 1,
             color="0.3")


def panel_maps(fig, gs_cell, maps: dict, mask_img, n: dict, outline_imgs: dict | None = None, tau_img=None,
               n_tau=None, fda_img=None, tau_min: float = 1.2, tau_diff: bool = False):
    """One row per group on the 1 mm MNI template (plus the average Read + tau-PET image on top with --tau_mean),
    outlines of the CenTauR regions, z under each slice column once, one L/R marker, and a numeric colour bar per
    row (each row scaled to its own maximum)."""
    from nilearn import datasets
    bg = datasets.load_mni152_template(resolution=1)
    brain = np.asarray(datasets.load_mni152_brain_mask(resolution=1).dataobj) > 0
    # outlines on a 1 mm grid, lightly smoothed, so they are not drawn as 2 mm steps
    def smooth(m):
        # continuous interpolation of the binary mask on purpose: with the light smoothing and the contour at 0.5 it
        # gives a smooth outline at the mask border instead of 2 mm steps; nilearn's warning about it is expected
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Resampling binary images")
            return image.smooth_img(image.resample_to_img(m, bg, interpolation="continuous", force_resample=True,
                                                          copy_header=True), fwhm=2)
    outlines = {k: smooth(v) for k, v in (outline_imgs or {}).items()}
    outline = None if mask_img is None or outlines else smooth(mask_img)
    n_rows = len(maps) + (tau_img is not None)
    sub = gs_cell.subgridspec(n_rows, 1, hspace=0.12 if tau_img is None else 0.3)  # room for the second title
    axes = []
    if tau_img is not None:
        ax = fig.add_subplot(sub[0])
        tau_row(fig, ax, tau_img, bg, brain, outlines, n_tau, None if fda_img is None else smooth(fda_img), tau_min, tau_diff)
        axes.append(ax)
    for k, (g, label) in enumerate(GROUPS, start=int(tau_img is not None)):
        # each row scaled to its own 99.5th percentile: compare patterns, not colour strength (strongly positive
        # scans change little when one patch is hidden, so their raw values are small)
        d = maps[g].get_fdata()
        vmax = float(np.percentile(np.abs(d[d != 0]), 99.5))
        ax = fig.add_subplot(sub[k])
        # drawn on the 1 mm template grid (continuous interpolation), so blob edges are not 2 mm steps
        # plus 3 mm display smoothing (occlusion patches are 8 mm), so the maps do not end in a hard brain-mask edge
        shown = image.resample_to_img(image.smooth_img(maps[g], fwhm=3), bg, interpolation="continuous",
                                      force_resample=True, copy_header=True)
        shown = nib.Nifti1Image((shown.get_fdata() * brain).astype(np.float32), shown.affine)  # colour only in the brain
        kw = dict(bg_img=bg, display_mode="z", cut_coords=CUTS, axes=ax, cmap=OCC_CMAP, vmax=vmax,
                  symmetric_cbar=True, threshold=vmax * 0.08, colorbar=False, black_bg=False, draw_cross=False,
                  annotate=False, dim=-0.3, resampling_interpolation="continuous")
        # weak values fade out, as in occlusion_group_maps.py and the per-scan maps (opacity follows strength,
        # solid from FADE x the top of the scale), instead of ending in a hard, fully opaque edge at the threshold
        fade = nib.Nifti1Image(np.nan_to_num(np.abs(shown.get_fdata())).astype(np.float32), shown.affine)
        try:
            disp = plotting.plot_stat_map(shown, transparency=fade, transparency_range=[0.0, FADE * vmax], **kw)
        except TypeError:  # nilearn < 0.11: no transparency, plain colours
            disp = plotting.plot_stat_map(shown, **kw)
        if outline is not None:
            disp.add_contours(outline, levels=[0.5], colors="0.1", linewidths=0.9)
        for name, img in outlines.items():
            disp.add_contours(img, levels=[0.5], colors=OUTLINE_COLOUR, linewidths=1.2, linestyles=OUTLINE_STYLES[name])
        ax.text(-0.01, 0.5, f"{label}\nn = {n[g]}", transform=ax.transAxes, ha="right", va="center",
                fontsize=TICK, color="0.1", fontweight="bold")  # black: group colours would read as part of the yellow/blue scale
        # colour bar for this row, in the map's own units
        pos = ax.get_position()
        cax = fig.add_axes([0.9, pos.y0 + pos.height * 0.12, 0.01, pos.height * 0.76])
        sm = matplotlib.cm.ScalarMappable(cmap=OCC_CMAP, norm=matplotlib.colors.Normalize(-vmax, vmax))
        cb = fig.colorbar(sm, cax=cax, ticks=[-vmax, 0, vmax])
        cb.ax.set_yticklabels([f"{-vmax:.2f}", "0", f"{vmax:.2f}"], fontsize=TICK - 1.5)
        cb.outline.set_visible(False)
        # the bar fades the same way as the maps, on the template's grey (as in occlusion_group_maps.py)
        vals = np.linspace(-vmax, vmax, 256)[:, None]
        rgba = OCC_CMAP(matplotlib.colors.Normalize(-vmax, vmax)(vals))
        rgba[..., 3] = np.clip(np.abs(vals) / (FADE * vmax), 0, 1)
        cax.imshow(np.full((256, 1, 3), 0.75), aspect="auto", origin="lower", extent=[0, 1, -vmax, vmax], zorder=2)
        cax.imshow(rgba, aspect="auto", origin="lower", extent=[0, 1, -vmax, vmax], zorder=3)
        axes.append(ax)
    # z of each slice column, once, under the last row; one L/R marker on the first slice
    for j, z in enumerate(CUTS):
        axes[-1].text((j + 0.5) / len(CUTS), -0.06, f"z = {z}", transform=axes[-1].transAxes, ha="center", va="top",
                      fontsize=TICK - 1, color="0.35")
    axes[0].text(0.5 / len(CUTS) - 0.055, 1.0, "L", transform=axes[0].transAxes, ha="center", va="bottom",
                 fontsize=TICK - 1, color="0.35")
    axes[0].text(0.5 / len(CUTS) + 0.055, 1.0, "R", transform=axes[0].transAxes, ha="center", va="bottom",
                 fontsize=TICK - 1, color="0.35")
    occ = axes[1:] if tau_img is not None else axes  # the occlusion rows
    if tau_img is not None:
        axes[0].set_title("Where read-positive scans have higher tau-PET signal" if tau_diff else "Average tau-PET, read-positive scans",
                          fontsize=TITLE, pad=12)
        occ[0].set_title("Group-average occlusion maps, held-out test set", fontsize=TITLE, pad=6)
    else:
        axes[0].set_title("Group-average occlusion maps, held-out test set", fontsize=TITLE, pad=12)  # n per row in the row labels
    fig.text(0.985, (occ[-1].get_position().y0 + occ[0].get_position().y1) / 2,
             "Drop in log-odds when hidden", rotation=90, ha="center",  # per-row scaling is in the caption
             va="center", fontsize=TICK - 1, color="0.3")
    return axes


def panel_shares(ax, table: pd.DataFrame, title: str):
    vol = table.loc["volume share"]
    x = np.arange(len(REGIONS))
    w = 0.34
    for j, (g, label) in enumerate(GROUPS):
        if g not in table.index:
            continue
        vals = [100 * table.loc[g, r] for r, _ in REGIONS]
        ax.bar(x + (j - 0.5) * w, vals, w, color=GROUP_COLOURS[g], label=label, edgecolor="white", linewidth=1, zorder=3)
    for i, (r, _) in enumerate(REGIONS):
        ax.plot([i - 1.2 * w, i + 1.2 * w], [100 * vol[r]] * 2, color="0.1", lw=1.8, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in REGIONS], fontsize=TICK)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="y", labelsize=TICK)
    ax.set_title(title, fontsize=TITLE - 1, pad=6)
    ax.grid(axis="x", visible=False)


def main():
    global CUTS
    args = parse_args()
    name = "figure_occlusion.png"
    if args.cuts and args.cuts != CUTS:
        CUTS = args.cuts
        name = f"figure_occlusion_z{'_'.join(str(z) for z in CUTS)}.png"
    run = Path(args.run_dir)
    ext_label = args.ext_label or {"OASIS": "OASIS-3"}.get(args.ext, args.ext)
    out = analysis_dir(run, args.ext.lower(), "ohbm2027")   # test next to the left-out cohort: with the external set
    out.mkdir(parents=True, exist_ok=True)

    test_dir = occlusion_dir(run, None)
    maps = {g: image.load_img(str(test_dir / f"group_mean_{g}.nii.gz")) for g, _ in GROUPS}
    mask_img = load_mask(Path(args.meta_mask), maps["TP"]) if args.meta_mask else None
    outline_imgs = {}
    if args.centaur_dir:
        for key in args.outlines:
            roi, f = OUTLINE_FILES[key]
            outline_imgs[roi] = load_mask(Path(args.centaur_dir) / f, maps["TP"])
    tau_img, n_tau, fda_img, tau_diff = None, None, None, False
    if args.tau_mean:
        tau_img = image.load_img(args.tau_mean)
        counts = Path(args.tau_mean).with_name("group_counts.csv")
        tau_diff = "difference" in Path(args.tau_mean).name  # difference_read_pos_minus_neg.nii.gz
        if counts.exists():
            c = pd.read_csv(counts, index_col=0)
            if "all" in c.index and "Read +" in c.columns:
                n_tau = f"{int(c.loc['all', 'Read +']):,}"
                if tau_diff and "Read −" in c.columns:
                    n_tau = f"{n_tau} / {int(c.loc['all', 'Read −']):,}"
    if args.fda_regions:
        f = nib.load(args.fda_regions)
        lab = np.asarray(f.dataobj)
        fda_img = nib.Nifti1Image(np.isin(lab, FDA_POSITIVE_LABELS).astype(np.float32), f.affine)
    map_kw = dict(outline_imgs=outline_imgs, tau_img=tau_img, n_tau=n_tau, fda_img=fda_img,
                  tau_min=args.tau_min if args.tau_min is not None else (0.1 if tau_diff else 1.2), tau_diff=tau_diff)
    extra = 0.0 if tau_img is None else 1.0  # one more map row
    outline_handles = ([Line2D([0], [0], color=FDA_COLOUR, lw=1.8)] if fda_img is not None and tau_img is not None else []) + \
        [Line2D([0], [0], color=OUTLINE_COLOUR, lw=1.2, ls=OUTLINE_STYLES[k],
                path_effects=[patheffects.withStroke(linewidth=2.6, foreground="0.35")]) for k in outline_imgs]
    outline_labels = ([FDA_NAME + " (top row)"] if fda_img is not None and tau_img is not None else []) + \
        [k.replace(" ROI", " ROI (CenTauR)") for k in outline_imgs]
    t_test = pd.read_csv(test_dir / "centaur_shares_by_group.csv", index_col=0)
    t_ext = pd.read_csv(occlusion_dir(run, args.ext) / "centaur_shares_by_group.csv", index_col=0)
    n = t_test["n"].dropna().astype(int).to_dict()

    sns.set_theme(style="whitegrid", palette=CUSTOM_PALETTE)
    if args.with_shares:  # maps + evidence shares per CenTauR region (poster version)
        t_ext = pd.read_csv(occlusion_dir(run, args.ext) / "centaur_shares_by_group.csv", index_col=0)
        fig = plt.figure(figsize=(10, 7.4 + 1.9 * extra + 0.3 * bool(outline_handles)))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0 + 0.5 * extra, 1], hspace=0.32 + 0.06 * bool(outline_handles), left=0.155, right=0.885,
                              top=0.95, bottom=0.12)
        map_axes = panel_maps(fig, gs[0], maps, mask_img, n, **map_kw)
        # panel B uses the full figure width (the maps above need margins for row labels and colour bars)
        y_top = gs[1].get_position(fig).y1
        bottom = fig.add_gridspec(1, 2, left=0.085, right=0.975, top=y_top, bottom=0.1, wspace=0.06)
        axl, axr = fig.add_subplot(bottom[0]), fig.add_subplot(bottom[1])
        panel_shares(axl, t_test, f"Held-out test set (n = {int(t_test['n'].sum())})")
        panel_shares(axr, t_ext, f"{ext_label}, external (n = {int(t_ext['n'].sum())})")
        axl.set_ylabel("Share of cortical evidence (%)", fontsize=LABEL)
        axr.set_yticklabels([])
        handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOURS[g]) for g, _ in GROUPS] + \
                  [Line2D([0], [0], color="0.1", lw=1.8)]
        if outline_handles:  # the outline belongs to panel A: its legend under the maps, not with panel B's
            maps_mid = (map_axes[-1].get_position().x0 + map_axes[-1].get_position().x1) / 2
            fig.legend(outline_handles, outline_labels, loc="upper center", ncol=3, fontsize=LEGEND, frameon=False,
                       bbox_to_anchor=(maps_mid, map_axes[-1].get_position().y0 - 0.022))
        fig.legend(handles, [lab for _, lab in GROUPS] + ["Share of cortex volume"],
                   loc="lower center", ncol=3, fontsize=LEGEND, frameon=False, bbox_to_anchor=(0.53, 0.012))  # just under the bar labels
        # panel letters at the same x (figure coordinates), each level with the top of its panel
        for ax, letter in [(map_axes[0], "A"), (axl, "B")]:
            fig.text(0.02, ax.get_position().y1 + 0.01, letter, ha="left", va="bottom", fontsize=LABEL + 2,
                     fontweight="bold")
    else:  # abstract version: the maps only
        fig = plt.figure(figsize=(10, 4.1 + 1.9 * extra + 0.4 * bool(outline_handles)))
        gs = fig.add_gridspec(1, 1, left=0.155, right=0.885, top=0.88, bottom=0.1 + 0.05 * bool(outline_handles))
        panel_maps(fig, gs[0], maps, mask_img, n, **map_kw)
        if outline_handles:
            fig.legend(outline_handles, outline_labels, loc="lower center", ncol=3, fontsize=LEGEND, frameon=False)

    big = out / "_figure_occlusion_large.png"
    fig.savefig(big, dpi=300, facecolor="white")
    plt.close(fig)
    img = Image.open(big)
    scale = WIDTH_PX / max(img.width, img.height)  # OHBM: at most 1000 px on either side
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    img.save(out / name, optimize=True)
    big.unlink()
    print(f"Saved {out / name} ({img.width} x {img.height} px)")


if __name__ == "__main__":
    main()

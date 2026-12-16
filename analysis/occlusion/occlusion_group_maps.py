#!/usr/bin/env python3
"""Where does the model find its evidence? Group occlusion maps and CenTauR-region shares, from the occlusion
maps of every scan in a set (submit_occlusion-all.sh + merge_occlusion_chunks.py).

The maps are 'pos vs neg' occlusion in log-odds: how much hiding a patch lowers the model's log-odds of
"positive" (above 0 = the patch supports positive, below 0 = it supports negative). Log-odds are on the same
scale in every scan, so the maps can be averaged without rescaling. MNI model only (all scans on one grid).

Outcome groups (cut-off 0.5): Model + / Read + (true positive), Model - / Read + (missed), Model - / Read -
(true negative), Model + / Read - (only shown when there are at least 5).

  1. Group means: one map per group; saved as NIfTI, an axial slice montage with the CenTauR meta-temporal
     region outlined, and a cortical surface view (the surface only samples the cortex - deep spots such as the
     choroid plexus show on the slices only).
  2. CenTauR region shares (main): per scan, the share of its positive evidence (sum of the map above 0) in
     the cortex that falls in each published CenTauR mask (meta-temporal, temporoparietal, mesial temporal,
     frontal; the masks overlap, so the shares do not add up to 1) and outside all of them. Cortex = the
     Desikan-Killiany cortical labels on the template (atlas_utils.py) plus the CenTauR masks themselves, so
     white matter and deep off-target spots do not count. Big regions get big shares by size alone, so each
     share is also given as an enrichment: share / the region's share of the cortex volume (1 = no more than
     its size; 3 = three times more evidence than its size).
     Off-target check: "Outside cortex" = the share of the scan's positive evidence in the whole brain that
     falls outside the cortex (white matter, deep structures such as the striatum / choroid plexus, brainstem,
     cerebellum). A different total from the CenTauR shares above (whole brain, not cortex).
  3. Test: meta-temporal (pre-specified, the comparator region) and temporoparietal share, true positives vs
     missed scans and true positives vs true negatives (permutation test on the difference in medians,
     10,000 shuffles; FDR over the four).
  3b. Amount, not share: the same comparisons on the AMOUNT of positive evidence inside each region (sum of the
     map above 0, in log-odds drop x voxels; same occlusion settings in every scan, so comparable across scans).
     A share can look the same when the total is small; the amount shows whether a group puts less evidence on
     the region. Own FDR family (the four share tests above are unchanged).
  4. FDA regions (optional, --regions; supplementary): the old shares in the atlas-based approximation of the
     TAUVID reading regions (whole brain, each region grown 6 mm), region_shares_fda_*.csv.

Usage:
    python analysis/occlusion/occlusion_group_maps.py <occlusion_all folder> --centaur_dir <data>/masks
        [--atlas_dir <DK atlas folder>] [--regions <fda_regions_MNI152NLin2009cAsym.nii.gz>] [--label "Held-out test"]
Outputs (<run>/analysis/<set>/occlusion/ for a run's occlusion_all folder, else <folder>/group_maps/; no IDs):
group_mean_<group>.nii.gz, group_montage.png, group_surface.png,
centaur_shares_by_group.csv (median share and enrichment per group, plus each region's volume share),
centaur_share_tests.csv, centaur_amount_by_group.csv, centaur_amount_tests.csv (and centaur_shares_per_scan.csv,
which has IDs); with --regions also
region_shares_fda_by_group.csv, region_share_fda_tests.csv, region_shares_fda_per_scan.csv.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image, plotting
from statsmodels.stats.multitest import multipletests

from analysis.common.atlas_utils import CENTAUR_FILES as CENTAUR, DKCortex
from analysis.common.paths import occlusion_group_dir
from analysis.viewers.make_case_viewer import MNI_2MM_RAS, MNI_SHAPE, brain_mask, on_mni_grid, region_zones

ZONES = {1: "Posterolateral temporal", 2: "Occipital", 3: "Parietal / precuneus", 4: "Frontal",
         5: "Anterolateral temporal", 6: "Mesial temporal", 0: "Rest of brain"}
FDA_POSITIVE = [1, 2, 3]
OUTSIDE = "Outside CenTauR regions"
OFF_CORTEX = "Outside cortex (share of whole-brain evidence)"
TESTED = ["Meta-temporal", "Temporoparietal"]
GROUPS = [("TP", "Model + / Read +", 1, 1), ("FN", "Model − / Read +", 1, 0),
          ("TN", "Model − / Read −", 0, 0), ("FP", "Model + / Read −", 0, 1)]
MIN_GROUP = 5
CUTS = [-30, -18, -6, 6, 18, 30, 42, 54]
# the per-scan occlusion maps' colours (src/vis.py WARM_COOL): red -> yellow = for positive, blue -> light cyan = for
# negative. Red-blue (RdBu) stays reserved for difference maps (voxelwise mean differences).
FADE = 0.5  # opacity rises linearly from 0 at zero to solid at FADE x the top of the scale
OCC_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "cool_warm_bright", [(0.0, "#a0ffff"), (0.25, "#2aa0ff"), (0.499, "#1040ff"),
                         (0.501, "#c00000"), (0.75, "#ff9900"), (1.0, "#ffff66")])  # axial slices (MNI z, mm)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vis_dir", nargs="?", help="Merged occlusion folder (one map per scan + summary.csv).")
    p.add_argument("--replot", default=None, help="Only redraw the montage from this folder's group_mean_*.nii.gz "
                   "(group averages, no per-scan maps needed); give the group sizes with --counts.")
    p.add_argument("--counts", default=None, help="With --replot: e.g. TP=86,TN=339,FN=29")
    p.add_argument("--vmax", type=float, default=None, help="With --replot: colour range (default: 99.5th percentile).")
    p.add_argument("--map_min_group", type=int, default=MIN_GROUP, help="Smallest group shown in the montage (tests "
                   "still need 5 scans); e.g. 1 to show the Model + / Read − scans too.")
    p.add_argument("--no_outline", action="store_true", help="Montage without the CenTauR meta-temporal outline.")
    p.add_argument("--universal", default="CenTauR.nii.gz", help="Universal CenTauR mask in --centaur_dir (the overlap of "
                   "six tracer-specific AD masks; the four regional masks lie inside it). Added if the file exists.")
    p.add_argument("--centaur_dir", default=None, help="Folder with the CenTauR masks (Meta_CenTauR.nii.gz, ...).")
    p.add_argument("--atlas_dir", default=None, help="DK atlas folder (default <proj>/data/atlases/lotter2025_mni_freesurfer).")
    p.add_argument("--regions", default=None, help="FDA region map from plot_fda_regions.py (optional, supplementary).")
    p.add_argument("--label", default="", help="Name of the set for figure titles, e.g. 'Held-out test'.")
    p.add_argument("--n_perm", type=int, default=10000)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def perm_test(a: np.ndarray, b: np.ndarray, n_perm: int, seed: int = 0) -> tuple[float, float]:
    """Difference in medians a - b, two-sided permutation p-value."""
    rng = np.random.default_rng(seed)
    obs = np.median(a) - np.median(b)
    pooled, n = np.concatenate([a, b]), len(a)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        hits += abs(np.median(pooled[:n]) - np.median(pooled[n:])) >= abs(obs) - 1e-12
    return float(obs), (hits + 1) / (n_perm + 1)


def montage(means: dict, n: dict, regions_img, vmax: float, title: str, out: Path,
            outline: str = "CenTauR meta-temporal"):
    """Axial slices, one row per group, in the style of ohbm_figure_occlusion.py: white background, red-blue map on
    the 1 mm template, group label left of each row, z under the last row, one L/R marker, one colour bar.
    All rows share one scale (the slides compare how much evidence each group has, not only where it lies)."""
    from nilearn import datasets
    bg = datasets.load_mni152_template(resolution=1)
    outline_1mm = None if regions_img is None else image.smooth_img(
        image.resample_to_img(regions_img, bg, interpolation="continuous", force_resample=True, copy_header=True), fwhm=2)
    brain = np.asarray(datasets.load_mni152_brain_mask(resolution=1).dataobj) > 0  # colour only inside the brain
    rows = [g for g in ("TP", "TN", "FN", "FP") if g in means]  # concordant first, Model − / Read + last
    fig = plt.figure(figsize=(13, 1.75 * len(rows) + 0.7), facecolor="white")
    left, right, top, bottom = 0.15, 0.87, 0.89, 0.08
    h = (top - bottom) / len(rows)
    axes = []
    for i, g in enumerate(rows):
        ax = fig.add_axes([left, top - (i + 1) * h, right - left, h * 0.96])
        name = dict((k, lab) for k, lab, _, _ in GROUPS)[g]
        shown = image.resample_to_img(image.smooth_img(means[g], fwhm=2), bg, interpolation="continuous",
                                      force_resample=True, copy_header=True)
        shown = nib.Nifti1Image((shown.get_fdata() * brain).astype(np.float32), shown.affine)
        kw = dict(bg_img=bg, display_mode="z", cut_coords=CUTS, axes=ax, figure=fig, cmap=OCC_CMAP, vmax=vmax,
                  symmetric_cbar=True, threshold=vmax * 0.08, colorbar=False, black_bg=False, draw_cross=False,
                  annotate=False, dim=-0.3, resampling_interpolation="continuous")
        # weak values fade out, as in the per-scan maps (opacity follows strength, solid at the top of the scale)
        fade = nib.Nifti1Image(np.nan_to_num(np.abs(shown.get_fdata())).astype(np.float32), shown.affine)
        try:
            disp = plotting.plot_stat_map(shown, transparency=fade, transparency_range=[0.0, FADE * vmax], **kw)
        except TypeError:  # nilearn < 0.11: no transparency, plain colours
            disp = plotting.plot_stat_map(shown, **kw)
        if outline_1mm is not None:
            disp.add_contours(outline_1mm, levels=[0.5], colors="0.1", linewidths=0.8)
        ax.text(-0.01, 0.5, f"{name}\nn = {n[g]}", transform=ax.transAxes, ha="right", va="center", fontsize=15)
        axes.append(ax)
    for j, z in enumerate(CUTS):
        axes[-1].text((j + 0.5) / len(CUTS), -0.04, f"z = {z}", transform=axes[-1].transAxes, ha="center",
                      va="top", fontsize=13, color="0.35")
    for lab, dx in (("L", -0.045), ("R", 0.045)):
        axes[0].text(0.5 / len(CUTS) + dx, 1.0, lab, transform=axes[0].transAxes, ha="center", va="bottom",
                     fontsize=13, color="0.35")
    cax = fig.add_axes([0.9, bottom + 0.25 * (top - bottom), 0.01, 0.5 * (top - bottom)])
    sm = matplotlib.cm.ScalarMappable(cmap=OCC_CMAP, norm=matplotlib.colors.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, cax=cax, ticks=[-vmax, 0, vmax])
    cb.ax.set_yticklabels([f"{-vmax:.2f}", "0", f"{vmax:.2f}"], fontsize=13)
    cb.outline.set_visible(False)
    vals = np.linspace(-vmax, vmax, 256)[:, None]  # the bar fades the same way as the maps, on the template's grey
    rgba = OCC_CMAP(matplotlib.colors.Normalize(-vmax, vmax)(vals))
    rgba[..., 3] = np.clip(np.abs(vals) / (FADE * vmax), 0, 1)
    cax.imshow(np.full((256, 1, 3), 0.75), aspect="auto", origin="lower", extent=[0, 1, -vmax, vmax], zorder=2)
    cax.imshow(rgba, aspect="auto", origin="lower", extent=[0, 1, -vmax, vmax], zorder=3)
    cb.set_label("Change in log-odds when hidden\n(red-yellow = for positive, blue = for negative)", fontsize=12,
                 color="0.3")
    fig.text(left, 0.985, "Group-average occlusion maps" + (f", {title.replace('Held-out', 'held-out')}" if title else ""), ha="left", va="top",
             fontsize=16)
    if outline_1mm is not None:
        fig.text(right, 0.985, f"Outline: {outline}", ha="right", va="top", fontsize=13, color="0.35")
    fig.savefig(out, facecolor="white", dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def surfaces(means: dict, n: dict, vmax: float, out: Path):
    paths = []
    for g, img in means.items():
        name = dict((k, lab) for k, lab, _, _ in GROUPS)[g]
        f = out.with_name(f"_surface_{g}.png")
        fig = plotting.plot_img_on_surf(img, views=["lateral", "medial"], hemispheres=["left", "right"], cmap="cold_hot",
                                        vmax=vmax, threshold=vmax * 0.05, colorbar=True, symmetric_cbar=True,
                                        title=f"{name} (n = {n[g]})")
        (fig[0] if isinstance(fig, tuple) else fig).savefig(f, dpi=110)
        plt.close("all")
        paths.append(f)
    # stack the per-group surface figures into one picture
    ims = [plt.imread(p) for p in paths]
    w = max(im.shape[1] for im in ims)
    stacked = np.concatenate([np.pad(im, ((0, 0), (0, w - im.shape[1]), (0, 0)), constant_values=1) for im in ims])
    plt.imsave(out, stacked)
    for p in paths:
        p.unlink()


def load_mask(path: Path) -> np.ndarray:
    """A mask (any MNI file) on the model's 2 mm MNI grid. The CenTauR files are 4D (x, y, z, 1): squeezed."""
    img = nib.load(path)
    img = nib.Nifti1Image(np.squeeze(np.asarray(img.dataobj)), img.affine)
    return image.resample_to_img(img, nib.Nifti1Image(np.zeros(MNI_SHAPE, np.int8), MNI_2MM_RAS),
                                 interpolation="nearest", force_resample=True, copy_header=True).get_fdata() > 0


def share_tests(shares: pd.DataFrame, cols: list, n_perm: int) -> pd.DataFrame:
    tests = []
    for col in cols:
        for a, b in [("TP", "FN"), ("TP", "TN")]:
            x = shares.loc[shares["group"] == a, col].dropna().to_numpy()
            y = shares.loc[shares["group"] == b, col].dropna().to_numpy()
            if len(x) >= MIN_GROUP and len(y) >= MIN_GROUP:
                d, p = perm_test(x, y, n_perm)
                tests.append({"region": col, "comparison": f"{a} vs {b}", "n": f"{len(x)} / {len(y)}",
                              "median_diff": d, "p": p})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_fdr"] = multipletests(tests["p"], method="fdr_bh")[1]
    return tests


def by_group(shares: pd.DataFrame, cols: list) -> pd.DataFrame:
    order = [g for g, _, _, _ in GROUPS]
    t = shares.groupby("group")[cols].median().reindex(order).dropna(how="all")
    t.insert(0, "n", shares.groupby("group").size())
    return t


def replot(args):
    folder = Path(args.replot)
    counts = {k: int(v) for k, v in (x.split("=") for x in args.counts.split(","))}
    means = {g: nib.load(folder / f"group_mean_{g}.nii.gz") for g in counts if (folder / f"group_mean_{g}.nii.gz").exists()}
    in_brain = brain_mask(MNI_SHAPE, MNI_2MM_RAS, 0)
    vmax = args.vmax or float(np.percentile(np.abs(np.concatenate([i.get_fdata()[in_brain] for i in means.values()])), 99.5))
    out = Path(args.out_dir) if args.out_dir else folder
    out.mkdir(parents=True, exist_ok=True)
    montage(means, counts, None, vmax, args.label, out / "group_montage_no_outline.png")
    print(f"[save] {out / 'group_montage_no_outline.png'} (colour range ±{vmax:.3f})")


def main():
    args = parse_args()
    if args.replot:
        return replot(args)
    if not (args.vis_dir and args.centaur_dir):
        raise SystemExit("vis_dir and --centaur_dir are needed (or --replot)")
    vis = Path(args.vis_dir)
    out = Path(args.out_dir) if args.out_dir else occlusion_group_dir(vis)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(vis / "summary.csv")
    summary = summary.dropna(subset=["visual_read", "pred"])
    in_brain = brain_mask(MNI_SHAPE, MNI_2MM_RAS, 0)

    # CenTauR masks and the cortex (DK cortex + the masks), on the model's MNI grid
    centaur = {name: load_mask(Path(args.centaur_dir) / f) & in_brain for name, f in CENTAUR.items()}
    any_centaur = np.logical_or.reduce(list(centaur.values()))
    cortex = (DKCortex(MNI_SHAPE, MNI_2MM_RAS, args.atlas_dir).mask | any_centaur) & in_brain
    regions = {**centaur, OUTSIDE: cortex & ~any_centaur}
    universal_f = Path(args.centaur_dir) / args.universal
    if universal_f.exists():  # whole AD-tau region (contains the four), cortex part only; added after the planned tests
        regions = {"Universal": load_mask(universal_f) & cortex, **regions}
    vol_share = {name: m.sum() / cortex.sum() for name, m in regions.items()}
    print(f"[masks] cortex {cortex.sum() * 8 / 1000:.0f} ml; volume share: "
          + ", ".join(f"{k} {v:.0%}" for k, v in vol_share.items()))
    outline_img = nib.Nifti1Image(centaur["Meta-temporal"].astype(np.int8), MNI_2MM_RAS)

    # FDA region zones (optional, supplementary)
    zones = None
    if args.regions:
        zones_1mm, z_aff = region_zones(Path(args.regions))
        zones = image.resample_to_img(nib.Nifti1Image(zones_1mm.astype(np.int16), z_aff),
                                      nib.Nifti1Image(np.zeros(MNI_SHAPE, np.int16), MNI_2MM_RAS),
                                      interpolation="nearest", force_resample=True,
                                      copy_header=True).get_fdata().astype(int)
        zones[~in_brain] = -1  # outside the brain: not counted at all

    sums, counts, shares, fda_shares = {}, {}, [], []
    for _, r in summary.iterrows():
        sid = int(r["ID"])
        f = vis / f"{sid}_occlusion_pos_vs_neg.nii.gz"
        if not f.exists():
            continue
        m = on_mni_grid(f)
        g = next(k for k, _, read, call in GROUPS if read == int(r["visual_read"]) and call == int(r["pred"]))
        sums[g] = m if g not in sums else sums[g] + m
        counts[g] = counts.get(g, 0) + 1
        pos = np.clip(m, 0, None)
        base = {"ID": sid, "group": g, "P_positive": r.get("P_positive", np.nan)}

        total = pos[cortex].sum()
        row = {**base, "cortical_positive_evidence": total}
        for name, mask in regions.items():
            row[f"{name} amount"] = pos[mask].sum()
            row[name] = row[f"{name} amount"] / total if total > 0 else np.nan
            row[f"{name} enrichment"] = row[name] / vol_share[name]
        brain_total = pos[in_brain].sum()
        row[OFF_CORTEX] = pos[in_brain & ~cortex].sum() / brain_total if brain_total > 0 else np.nan
        shares.append(row)

        if zones is not None:
            pos_b = pos * in_brain
            tot_b = pos_b.sum()
            frow = {**base, "total_positive_evidence": tot_b}
            for z, name in ZONES.items():
                frow[name] = pos_b[zones == z].sum() / tot_b if tot_b > 0 else np.nan
            frow["FDA positive regions"] = sum(frow[ZONES[z]] for z in FDA_POSITIVE) if tot_b > 0 else np.nan
            fda_shares.append(frow)
    if not shares:
        raise SystemExit(f"No <ID>_occlusion_pos_vs_neg.nii.gz for the IDs in {vis}/summary.csv")
    shares = pd.DataFrame(shares)
    shares.to_csv(out / "centaur_shares_per_scan.csv", index=False)

    # group means (groups with at least MIN_GROUP scans)
    means = {}
    for g, _, _, _ in GROUPS:
        if counts.get(g, 0) >= args.map_min_group:
            img = nib.Nifti1Image((sums[g] / counts[g]).astype(np.float32), MNI_2MM_RAS)
            nib.save(img, out / f"group_mean_{g}.nii.gz")
            means[g] = img
    if means:
        vmax = args.vmax or float(np.percentile(np.abs(np.concatenate([i.get_fdata()[in_brain] for i in means.values()])), 99.5))
        montage(means, counts, None if args.no_outline else outline_img, vmax, args.label, out / "group_montage.png")
        surfaces(means, counts, vmax, out / "group_surface.png")

    # CenTauR shares by group (+ each region's volume share for reference) and tests
    names = list(regions)
    cols = names + [f"{k} enrichment" for k in names] + [OFF_CORTEX]
    table = by_group(shares, cols)
    off_vol = (in_brain & ~cortex).sum() / in_brain.sum()
    table.loc["volume share"] = {"n": np.nan, **vol_share, **{f"{k} enrichment": 1.0 for k in names}, OFF_CORTEX: off_vol}
    table.to_csv(out / "centaur_shares_by_group.csv")
    tests = share_tests(shares, TESTED, args.n_perm)
    tests.to_csv(out / "centaur_share_tests.csv", index=False)
    amount_cols = ["cortical_positive_evidence"] + [f"{k} amount" for k in TESTED]
    by_group(shares, amount_cols).to_csv(out / "centaur_amount_by_group.csv")
    amount_tests = share_tests(shares, amount_cols, args.n_perm)
    amount_tests.to_csv(out / "centaur_amount_tests.csv", index=False)
    if "Universal" in shares:  # its own file: added after the planned meta-temporal / temporoparietal tests
        share_tests(shares, ["Universal"], args.n_perm).to_csv(out / "centaur_universal_tests.csv", index=False)

    labels = dict((k, lab) for k, lab, _, _ in GROUPS)
    print(f"{args.label or vis.name}: {len(shares)} scans with maps "
          + ", ".join(f"{labels[g]} {counts[g]}" for g, _, _, _ in GROUPS if g in counts))
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print("\nMedian share of each scan's cortical positive evidence, by group (last row: share of the cortex volume):")
        print(table[["n"] + names].rename(index=labels).to_string())
        print("\nEnrichment (share / volume share; 1 = no more than the region's size):")
        print(table[[f"{k} enrichment" for k in names]].rename(index=labels).drop(index="volume share").to_string())
        print(f"\nOff-target check, median share of whole-brain positive evidence outside the cortex "
              f"(last row: share of the brain volume):")
        print(table[[OFF_CORTEX]].rename(index=labels).to_string())
    if len(tests):
        print("\nShare in CenTauR regions (permutation test, difference in medians, FDR over all four):")
        for _, t in tests.iterrows():
            print(f"  {t['region']}, {t['comparison']} (n {t['n']}): {t['median_diff']:+.3f}, p = {t['p']:.3g}, "
                  f"FDR {t['p_fdr']:.3g}")

    if len(amount_tests):
        print("\nAmount of positive evidence (sum of log-odds drop; median per group):")
        with pd.option_context("display.width", 220, "display.float_format", "{:.1f}".format):
            print(by_group(shares, amount_cols).rename(index=labels).to_string())
        print("Amount, permutation test (difference in medians, own FDR family):")
        for _, t in amount_tests.iterrows():
            print(f"  {t['region']}, {t['comparison']} (n {t['n']}): {t['median_diff']:+.1f}, p = {t['p']:.3g}, "
                  f"FDR {t['p_fdr']:.3g}")

    if fda_shares:  # supplementary: the FDA-region approximation, as before
        fda = pd.DataFrame(fda_shares)
        fda.to_csv(out / "region_shares_fda_per_scan.csv", index=False)
        fcols = ["FDA positive regions"] + [ZONES[z] for z in [4, 5, 6, 0]] + [ZONES[z] for z in FDA_POSITIVE]
        by_group(fda, fcols).to_csv(out / "region_shares_fda_by_group.csv")
        ft = share_tests(fda, ["FDA positive regions"], args.n_perm)
        ft.to_csv(out / "region_share_fda_tests.csv", index=False)
        print("\nSupplementary, FDA-region approximation (whole brain): share in the FDA positive regions")
        for _, t in ft.iterrows():
            print(f"  {t['comparison']} (n {t['n']}): {t['median_diff']:+.3f}, p = {t['p']:.3g}, FDR {t['p_fdr']:.3g}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

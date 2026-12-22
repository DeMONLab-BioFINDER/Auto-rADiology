#!/usr/bin/env python3
"""One .html per scan: what the reader saw next to what the model saw, two linked NiiVue brains.

  left   the scan as SUVR (divided by its own whole-cerebellum mean) in the readers' colour scale: grey
         (black = low; the readers' display was inverted, white = low) up to 1.65 x cerebellum, then purple / dark blue / cyan / teal / light green / yellow /
         orange / red bands, scale top 5.89 x cerebellum (1.65 at 28% of the bar, as measured on the Moscoso
         supplement colour bars). Readers had a hand-traced cerebellum on reoriented native images; this is the
         Centiloid whole-cerebellum mask in MNI space instead, so it is close to their display, not identical.
  right  the model's input in grey (as under the occlusion PNGs) with the occlusion map drawn exactly like the PNGs
         (src/vis.py): 'pos vs neg' red -> yellow = supports positive, blue -> light cyan = supports negative;
         'class' dark red -> yellow; opacity follows strength (0 = see-through, solid 0.9 at the top and above);
         colour top = the map's 99th percentile or --color_max; vertical colour bar faded the same way on grey.
  click  the values under the cursor, and (with --regions) which quadrant / FDA region / CenTauR region it is in.
  third  (with --regions) a reading guide on this scan (grey), same slice as the other two, three choices for the lab
         to compare:
         Quadrants (default)  the temporal lobe quadrants guide of the TAUVID label, drawn like Karagianni 2026 Fig. 1B:
                     green tint = front (ALT, AMT, "negative signal"), red tint = back (PLT, PMT, "positive signal"),
                     dashed front / back and inner / outer lines; temporal-lobe slices only. Lines at the crosshairs
                     of --regions (front / back just behind the brainstem nuclei, inner / outer through the temporal
                     pole; read back from the region map).
         FDA         the FDA read regions (atlas approximation) on the MNI template, one checkbox per region in the
                     label's two groups; FDA 3D = the same as see-through 3D surfaces (Plotly).
         CenTauR     (with --centaur_dir) the CenTauR regions of interest (Universal, Meta temporal,
                     Temporo-parietal, Mesial temporal, Frontal), one checkbox each, colours as Karagianni 2026 Fig. 1A.

Page: header with the read, the model call (P >= 0.5) and whether they agree; axial / coronal / sagittal / all three
(all brains together, axial first like the readers); a slice slider with a small template picture showing where the
slice is (scrolling on a brain moves the slice and the slider with it; also <- -> buttons); a zoom slider (or
pinch / ctrl + scroll); occlusion map choice (+ / -, class, off); "Whole head" shows the
image without the brain mask (the readers saw the whole head: off-target signal in meninges / skull / sinuses then
shows as such); "Go to" buttons jump to the strongest occlusion evidence each way; right-drag pans (NiiVue's default
right-drag changes the contrast, which would change the colour scales), Reset view undoes zoom / pan. The layout
follows the window size (three brains side by side, fewer per row in a narrow window). Voxels are drawn as they are
(nearest neighbour), so the page is as sharp as the occlusion PNGs. NiiVue is loaded from the web, the images are
inside the page.

MNI model only: the FDA regions are in MNI space, and only MNI-model inputs (91 x 109 x 91, 2 mm) sit on that grid.
run_vis.py saves the maps without a position (identity affine); the MNI grid is put back here.

Inputs:
  --vis_dir   an occlusion run folder from run_vis.py / submit_occlusion-cases.sh: <ID>_input.nii.gz,
              <ID>_occlusion_pos_vs_neg.nii.gz, <ID>_occlusion_class.nii.gz, summary.csv
  --pkl_dir + --cbl_mask   original MNI images (tau_batch_*.pkl, same IDs as the run) and the whole-cerebellum mask
              (Centiloid voi_WhlCbl_2mm.nii) for the left brain. Without them the left brain shows the model input on a
              plain heat scale instead (no reader scale: the input is not SUVR).

Usage (Berzelius login node, from the repo; then copy the .html files to the Mac):
    python analysis/viewers/make_case_viewer.py \\
        --vis_dir <model>/validation/visualization/occlusion_cases_logit_gaussian_mask4_ov0.5 \\
        --pkl_dir /proj/berzelius-2024-156/dataset/tau-PET/tau_T1MNI \\
        --cbl_mask ../data/masks/voi_WhlCbl_2mm.nii \\
        --regions <proj_path>/results/fda_regions/fda_regions_MNI152NLin2009cAsym.nii.gz
Output: <vis_dir>/viewers/<ID>_viewer.html (or --out_dir).
"""
import argparse
import base64
import gzip
import io
import json
import pickle
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image
from matplotlib import colors as mcolors
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

from analysis.viewers.make_niivue_viewer import NIIVUE, REGION_COLOURS, REGION_NAMES

PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"  # pinned; 3D FDA view only

SHOWN_FIRST = (1, 2, 3)  # FDA regions ticked on opening: the ones that make a read positive; the others can be ticked
# TAUVID label 2.6: positive = raised neocortical uptake in PLT, occipital or parietal / precuneus (with or without
# frontal); negative = none, or raised uptake isolated to mesial temporal, anterolateral temporal and/or frontal
REGION_STATUS = {1: "raised uptake here = positive", 2: "raised uptake here = positive",
                 3: "raised uptake here = positive", 4: "uptake only here = still negative",
                 5: "uptake only here = still negative", 6: "uptake only here = still negative"}
REGION_OPACITY = 0.75  # FDA regions over the template: the anatomy still shows through
# reading guide, quadrants: tints as the temporal lobe quadrants guide (Karagianni 2026 Fig. 1B, after the TAUVID label)
QUAD_FRONT, QUAD_BACK, QUAD_OPACITY = "#3f9b4a", "#c0392b", 0.32
TEMPORAL = (1, 5, 6)  # PLT, ALT, mesial temporal in the region map (plot_fda_regions.GROUPS order)
# reading guide, CenTauR: (name, file in --centaur_dir, colour as Karagianni 2026 Fig. 1A); drawn in this order
CENTAUR_ROIS = [("Universal", "CenTauR.nii.gz", "#E5A92E"), ("Meta temporal", "Meta_CenTauR.nii.gz", "#2F4BD8"),
                ("Temporo-parietal", "TP_CenTauR.nii.gz", "#2E9E3E"), ("Mesial temporal", "Mesial_CenTauR.nii.gz", "#A3A3F5"),
                ("Frontal", "Frontal_CenTauR.nii.gz", "#D5332B")]
CENTAUR_SHOWN_FIRST = ("Meta temporal",)

# "About this scan" section: CenTauR regional SUVRs and the SUVR equal to CTRz = 2 for flortaucipir (Villemagne 2023
# equations; the CTRz > 2 positivity cut-off used by Karagianni 2026)
CENTAUR = [("Universal", "Universal", 1.31), ("MetaTemporal", "Meta-temporal", 1.34),
           ("MesialTemporal", "Mesial temporal", 1.35), ("TemporoParietal", "Temporo-parietal", 1.30),
           ("Frontal", "Frontal", 1.29)]
DX_NAMES = {"cu": "Cognitively unimpaired (CU)", "mci": "MCI", "alzcs dem": "AD dementia"}
READ_COLS = ["read_1", "read_2", "read_3"]

# MNI model input grid (tau_T1MNI_pts, RAS), the same as voxelwise_visual_read.py
MNI_2MM_RAS = np.array([[2.0, 0, 0, -90], [0, 2.0, 0, -126], [0, 0, 2.0, -72], [0, 0, 0, 1]])
MNI_SHAPE = (91, 109, 91)

# readers' colour scale (memory: visual-read method notes): bar 0..SUVR_TOP, 1.65 x cerebellum at 28% of the bar
SUVR_TRANSITION, TRANSITION_AT = 1.65, 0.28
SUVR_TOP = SUVR_TRANSITION / TRANSITION_AT  # 5.89
BAND_EDGES = [0.28, 0.33, 0.42, 0.52, 0.625, 0.715, 0.81, 0.90, 1.0]  # share of the bar
BAND_COLOURS = ["#7f3f98", "#1f2a9c", "#00bfe8", "#00897b", "#8fdc5a", "#ffe600", "#ff9100", "#e3000f"]
GREY_LOW, GREY_HIGH = "#000000", "#c8c8c8"  # grey below the transition: black = low (the readers used inverted grey,
# white = low; flipped here so the brain sits on black like the right brain - the 1.65 transition and bands are unchanged)

# occlusion colours, copied from src/vis.py (WARM, WARM_COOL) so the viewer matches the PNGs
WARM = ["#c00000", "#ff3000", "#ff9900", "#ffff66"]
POS = ["#c00000", "#ff9900", "#ffff66"]   # WARM_COOL above 0: near zero -> top
NEG = ["#1040ff", "#2aa0ff", "#a0ffff"]   # WARM_COOL below 0: near zero -> most negative
# the same colour maps as src/vis.py, used to colour the map voxel by voxel exactly like the PNGs
WARM_CMAP = mcolors.LinearSegmentedColormap.from_list("warm", WARM)
WARM_COOL = mcolors.LinearSegmentedColormap.from_list(
    "cool_warm_bright", [(0.0, "#a0ffff"), (0.25, "#2aa0ff"), (0.499, "#1040ff"),
                         (0.501, "#c00000"), (0.75, "#ff9900"), (1.0, "#ffff66")])
RGBA = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1"), ("A", "u1")])
PET_DIM = 1.3  # src/vis.py: grey top = 1.3 x the 99.5th percentile, so yellow still stands out
ZONE_MM = 6  # each FDA region (a thin cortical ribbon in the atlas) is grown this far, so a click near it finds it


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vis_dir", required=True, help="Occlusion run folder (run_vis.py output).")
    p.add_argument("--ids", default=None, help="Comma-separated IDs (default: every <ID>_input.nii.gz in --vis_dir).")
    p.add_argument("--pkl_dir", default=None, help="Original MNI images (tau_batch_*.pkl) for the SUVR / reader view.")
    p.add_argument("--cbl_mask", default=None, help="Whole-cerebellum mask (Centiloid voi_WhlCbl_2mm.nii).")
    p.add_argument("--mask_erode", type=int, default=1, help="Voxels to shrink the cerebellum mask by (as before: 1).")
    p.add_argument("--regions", default=None, help="FDA region map (plot_fda_regions.py): click readout names the region; third brain shows the regions in 3D.")
    p.add_argument("--centaur_dir", default=None,
                   help="Folder with the CenTauR masks (CenTauR.nii.gz, Meta_CenTauR.nii.gz, TP_CenTauR.nii.gz, "
                        "Mesial_CenTauR.nii.gz, Frontal_CenTauR.nii.gz; missing ones are left out): adds the CenTauR "
                        "choice to the reading guide.")
    p.add_argument("--color_max", type=float, default=None,
                   help="Top of the occlusion colour scale (default: each map's 99th percentile, like the PNGs).")
    p.add_argument("--demo_csv", default=None,
                   help="Demographics csv (ID, site, age, gender, dx, CDR, CDR_SB, apoe, amyloid_status, CL, CenTauR "
                        "SUVRs) for the 'About this scan' section. Has clinical data: the pages stay on Berzelius.")
    p.add_argument("--votes", default=None, help="Per-reader votes csv (ID, read_1..3, visual_read_3_cat).")
    p.add_argument("--female_code", type=float, default=2, help="Value of `gender` meaning female (as describe_dataset.py).")
    p.add_argument("--out_dir", default=None, help="Default <vis_dir>/viewers.")
    args = p.parse_args()
    if bool(args.pkl_dir) != bool(args.cbl_mask):
        p.error("--pkl_dir and --cbl_mask go together (reader view)")
    return args


def nifti_b64(data: np.ndarray, affine: np.ndarray) -> str:
    img = nib.Nifti1Image(np.asarray(data), affine)
    buf = io.BytesIO()
    buf.write(gzip.compress(img.to_bytes(), compresslevel=6))
    return base64.b64encode(buf.getvalue()).decode()


def on_mni_grid(path: Path) -> np.ndarray:
    x = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    if x.shape != MNI_SHAPE:
        raise SystemExit(f"{path.name} is {x.shape}, not the MNI grid {MNI_SHAPE}: this viewer is for the MNI model "
                         "only (2 mm / raw inputs are in each scan's own space, so the FDA regions would not line up).")
    return x


def robust_top(m: np.ndarray, signed: bool, pct: float = 99.0) -> float:
    """src/vis.py robust_top: the pct percentile of the non-zero (absolute) values."""
    v = np.abs(m) if signed else np.clip(m, 0, None)
    v = v[v > 0]
    return float(np.percentile(v, pct)) if v.size else 1.0


def colormap(stops: list, overlay: bool = False) -> dict:
    """NiiVue colormap from [(index 0-255, '#rrggbb'), ...]; NiiVue blends between the given indices.
    overlay=True: index 0 see-through, because NiiVue paints an overlay's values below cal_min in the colour
    at index 0 (opaque there = the whole volume covered)."""
    cm = {"R": [], "G": [], "B": [], "A": [], "I": []}
    if overlay:
        stops = [(0, stops[0][1])] + [(max(i, 1), c) for i, c in stops]
    for n, (idx, hexcol) in enumerate(stops):
        for k, i in zip("RGB", (1, 3, 5)):
            cm[k].append(int(hexcol[i:i + 2], 16))
        cm["A"].append(0 if overlay and n == 0 else 255)
        cm["I"].append(int(idx))
    return cm


def occlusion_rgba(m: np.ndarray, signed: bool, top: float) -> np.ndarray:
    """src/vis.py _overlay_rgba as a colour volume: colour from the map, opacity 0.9 x strength / top (capped).
    Coloured here rather than in NiiVue, which draws every coloured voxel solid in its slice view."""
    cmap, norm = (WARM_COOL, mcolors.Normalize(-top, top)) if signed else (WARM_CMAP, mcolors.Normalize(0, top))
    rgba = cmap(norm(m))
    strength = np.abs(m) if signed else np.clip(m, 0, None)
    rgba[..., 3] = 0.9 * np.clip(strength / top, 0, 1)
    out = np.zeros(m.shape, RGBA)
    for k, c in enumerate("RGBA"):
        out[c] = np.round(rgba[..., k] * 255).astype(np.uint8)
    return out


def faded_colormap(colours: list) -> dict:
    """256-step NiiVue colormap: colours spread evenly, opacity rising from 0 (see-through) to 0.9 at the top,
    like src/vis.py _overlay_rgba (alpha = 0.9 x strength / top)."""
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colours], float)
    f = np.arange(256) / 255
    cm = {k: np.interp(f, np.linspace(0, 1, len(colours)), rgb[:, n]).round().astype(int).tolist()
          for n, k in enumerate("RGB")}
    cm["A"] = (0.9 * 255 * f).round().astype(int).tolist()
    cm["I"] = list(range(256))
    return cm


def faded_css(colours: list, lo: float, hi: float) -> list:
    """CSS gradient stops (bottom lo% -> top hi%) for the same colours and fading, for the colour bar."""
    cm = faded_colormap(colours)
    out = []
    for k in range(0, 256, 32) if hi > lo else range(255, -1, -32):
        pos = lo + (hi - lo) * k / 255
        out.append(f"rgba({cm['R'][k]},{cm['G'][k]},{cm['B'][k]},{cm['A'][k] / 255:.2f}) {pos:.1f}%")
    k = 255
    out.append(f"rgba({cm['R'][k]},{cm['G'][k]},{cm['B'][k]},0.90) {hi:.1f}%") if hi > lo else \
        out.insert(0, f"rgba({cm['R'][k]},{cm['G'][k]},{cm['B'][k]},0.90) {hi:.1f}%")
    return out


def vbar(stops: list, ticks: list, label: str, vt: str) -> str:
    """Vertical colour bar beside the brain, on the PNGs' grey (0.55), ticks on the right."""
    t = "".join(f"<span style='bottom:{b}%'>{txt}</span>" for b, txt in ticks)
    return (f"<div class='vbar occ' data-for='{vt}'><div class='vgrad' style='background:linear-gradient(to top, "
            f"{', '.join(stops)}), #8c8c8c'></div><div class='vticks'>{t}</div><div class='vlabel'>{label}</div></div>")


def even(colours: list) -> list:
    return [(round(k * 255 / (len(colours) - 1)), c) for k, c in enumerate(colours)]


def reader_colormap() -> dict:
    """Inverted grey ramp up to the transition, then flat colour bands (two stops per band, so no blending)."""
    t = round(TRANSITION_AT * 255)
    stops = [(0, GREY_LOW), (t - 1, GREY_HIGH)]
    for lo, hi, c in zip(BAND_EDGES[:-1], BAND_EDGES[1:], BAND_COLOURS):
        stops += [(round(lo * 255), c), (round(hi * 255) - (0 if hi == 1.0 else 1), c)]
    # index 0 (outside the brain) see-through: the page background shows there
    return colormap(stops, overlay=True)


def reader_gradient_css() -> str:
    parts = [f"{GREY_LOW} 0%", f"{GREY_HIGH} {TRANSITION_AT * 100:.1f}%"]
    for lo, hi, c in zip(BAND_EDGES[:-1], BAND_EDGES[1:], BAND_COLOURS):
        parts += [f"{c} {lo * 100:.1f}%", f"{c} {hi * 100:.1f}%"]
    return "linear-gradient(to top, " + ", ".join(parts) + ")"


def load_cbl_mask(path: Path, shape, affine, erode: int) -> np.ndarray:
    from nilearn import image  # only needed for the reader view
    target = nib.Nifti1Image(np.zeros(shape, np.int8), affine)
    m = image.resample_to_img(nib.load(path), target, interpolation="nearest", force_resample=True,
                              copy_header=True).get_fdata() > 0.5
    if erode:
        m = binary_erosion(m, iterations=erode)
    if not m.any():
        raise SystemExit(f"{path.name} is empty after {erode}-voxel erosion")
    return m


def suvr_scans(pkl_dir: Path, ids: set, mask_path: Path, erode: int) -> dict:
    """ID -> (SUVR volume, affine, cerebellum coverage) from the original pkls; IDs index batches like src/data.py."""
    out, mask, batch_len = {}, None, None
    for f in sorted(pkl_dir.glob("tau_batch_*.pkl")):
        b = int(f.stem.split("_")[-1])
        if batch_len is not None and not any(b * batch_len <= i < (b + 1) * batch_len for i in ids):
            continue
        with open(f, "rb") as fh:
            data = pickle.load(fh)
        batch_len = batch_len or len(data)
        for idx, sample in enumerate(data):
            scan_id = b * batch_len + idx
            if scan_id not in ids:
                continue
            x = np.nan_to_num(np.squeeze(np.asarray(sample["image"], dtype=np.float64)), nan=0.0, posinf=0.0, neginf=0.0)
            affine = np.asarray(sample["meta"]["affine"], dtype=float)
            if mask is None:
                mask = load_cbl_mask(mask_path, x.shape, affine, erode)
            v = x[mask]
            coverage = float((v > 0).mean())
            ref = float(v[v > 0].mean()) if (v > 0).any() else float("nan")
            out[scan_id] = (x / ref if np.isfinite(ref) and ref > 0 else np.zeros_like(x), affine, coverage)
        if ids <= set(out):
            break
    return out


def brain_mask(shape, affine, dilate_vox: int) -> np.ndarray:
    """nilearn's MNI152 brain mask on a given grid, grown by a few voxels (keeps the cortex edge, drops scalp / noise)."""
    from nilearn import datasets, image
    target = nib.Nifti1Image(np.zeros(shape, np.int8), affine)
    m = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=1), target, interpolation="nearest",
                              force_resample=True, copy_header=True).get_fdata() > 0
    return binary_dilation(m, iterations=dilate_vox) if dilate_vox else m


def region_zones(path: Path):
    """The FDA regions as zones: inside the brain, every voxel within ZONE_MM of a region's cortex gets that region
    (nearest one). Only used to name the region under the cursor. Returns (zones 0-6, affine)."""
    img = nib.load(path)
    lab = np.asarray(img.dataobj).astype(np.int8)
    vox_mm = np.sqrt((img.affine[:3, :3] ** 2).sum(0))
    dist, idx = distance_transform_edt(lab == 0, sampling=vox_mm, return_indices=True)
    zones = lab[tuple(idx)]
    zones[(dist > ZONE_MM) | ~brain_mask(lab.shape, img.affine, 0)] = 0
    return zones, img.affine


def surface_volume(mask: np.ndarray, affine: np.ndarray, sigma: float, step: int = 1) -> dict:
    """A region as a smoothed 0..255 volume cropped to its box, for a Plotly isosurface at 127.5 (= the smoothed mask
    cut at 0.5), the same surfaces as plot_fda_regions.py's 3D page. Grid must be axis-aligned (RAS templates are)."""
    from scipy.ndimage import gaussian_filter
    assert np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3]))), "surface_volume needs an axis-aligned grid"
    m = gaussian_filter(mask.astype(np.float32), sigma)
    idx = np.argwhere(m > 0.05)
    lo, hi = np.maximum(idx.min(0) - 2, 0), np.minimum(idx.max(0) + 3, m.shape)
    sub = m[lo[0]:hi[0]:step, lo[1]:hi[1]:step, lo[2]:hi[2]:step]
    q = np.clip(np.rint(255 * sub), 0, 255).astype(np.uint8)
    return {"b64": base64.b64encode(q.tobytes()).decode(), "shape": list(q.shape),
            "origin": nib.affines.apply_affine(affine, lo).round(3).tolist(),
            "spacing": (np.diag(affine[:3, :3]) * step).round(3).tolist()}


def template_on_grid() -> np.ndarray:
    """nilearn's MNI152 template on the model's 2 mm MNI grid (for the slice locator pictures)."""
    from nilearn import datasets
    t = image.resample_to_img(datasets.load_mni152_template(resolution=2),
                              nib.Nifti1Image(np.zeros(MNI_SHAPE, np.int8), MNI_2MM_RAS),
                              interpolation="continuous", force_resample=True, copy_header=True)
    return np.asarray(t.dataobj, dtype=np.float32)


def png_b64(a: np.ndarray) -> str:
    from matplotlib import image as mpimg
    buf = io.BytesIO()
    mpimg.imsave(buf, a, cmap="gray", vmin=0, vmax=float(np.percentile(a[a > 0], 99.5)), format="png")
    return base64.b64encode(buf.getvalue()).decode()


def locator(in_brain: np.ndarray):
    """Brain extent in mm (slider ranges) and two small template pictures cropped to it: a sagittal one (back on the
    left, like NiiVue) for the axial / coronal slider and an axial one (front at the top, left on the left) for the
    sagittal slider."""
    idx = np.argwhere(in_brain)
    lo, hi = idx.min(0), idx.max(0)
    ext = {a: [float(MNI_2MM_RAS[k, 3] + 2 * lo[k]), float(MNI_2MM_RAS[k, 3] + 2 * hi[k])] for k, a in enumerate("xyz")}
    t = template_on_grid()
    t = t[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
    sag = t[t.shape[0] // 2].T[::-1]                             # rows top -> bottom, columns back -> front
    ax = t[:, :, int(round((10 - ext["z"][0]) / 2))].T[::-1]      # z = +10 mm; rows front -> back, columns left -> right
    return ext, {"sag": png_b64(sag), "ax": png_b64(ax)}


def jump_targets(maps: dict, in_brain: np.ndarray) -> list:
    """'Go to' buttons: the strongest occlusion evidence each way, in MNI mm."""
    mm = lambda flat: [float(v) for v in nib.affines.apply_affine(MNI_2MM_RAS, np.unravel_index(flat, MNI_SHAPE))]
    out = []
    if "pos_vs_neg" in maps:
        m = np.where(in_brain, maps["pos_vs_neg"], 0)
        if m.max() > 0:
            out.append({"label": "Strongest pull to +", "mm": mm(np.argmax(m)), "cls": "pos"})
        if m.min() < 0:
            out.append({"label": "Strongest pull to −", "mm": mm(np.argmin(m)), "cls": "neg"})
    elif "class" in maps:
        m = np.where(in_brain, maps["class"], 0)
        if m.max() > 0:
            out.append({"label": "Strongest evidence", "mm": mm(np.argmax(m)), "cls": "pos"})
    return out


def by_id(path):
    if not path:
        return None
    d = pd.read_csv(path)
    d = d.loc[:, ~d.columns.astype(str).str.startswith("Unnamed")]
    d = d[pd.to_numeric(d["ID"], errors="coerce").notna()]
    return d.assign(ID=d["ID"].astype(int)).drop_duplicates("ID").set_index("ID")


def row_of(table, scan_id):
    return table.loc[scan_id] if table is not None and scan_id in table.index else None


def num(row, col):
    v = pd.to_numeric(row.get(col, np.nan), errors="coerce") if row is not None else np.nan
    return None if pd.isna(v) else float(v)


def vote_summary(v) -> tuple[list, str]:
    """[(grade 0/1/2), ...] for each reader who read the scan, and e.g. '2 of 3 readers positive'."""
    reads = [int(num(v, c)) for c in READ_COLS if v is not None and num(v, c) is not None]
    if not reads:
        return [], ""
    pos = sum(r > 0 for r in reads)
    text = ("single reader" if len(reads) == 1 else
            f"{pos} of {len(reads)} readers said positive" + (" · unanimous" if pos in (0, len(reads)) else " · split vote"))
    return reads, text


def info_section(demo, votes, summ, female_code: float) -> str:
    """'About this scan': person, amyloid, reads + model, CenTauR regional SUVRs. Empty if nothing is known."""
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    dl = lambda items: "<dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items if v is not None) + "</dl>"
    cards = []

    if demo is not None:
        age, sex, cdr, cdrsb, apoe = (num(demo, c) for c in ("age", "gender", "CDR", "CDR_SB", "apoe"))
        dx = demo.get("dx", np.nan)
        cards.append(("Person", dl([
            ("Age", f"{age:.0f}" if age is not None else None),
            ("Sex", None if sex is None else ("Female" if sex == female_code else "Male")),
            ("Diagnosis", None if pd.isna(dx) else esc(DX_NAMES.get(str(dx).strip().lower(), dx))),
            ("CDR", f"{cdr:g}" + (f" <span class='muted'>(sum of boxes {cdrsb:g})</span>" if cdrsb is not None else "")
             if cdr is not None else (f"sum of boxes {cdrsb:g}" if cdrsb is not None else None)),
            ("Cohort", None if pd.isna(demo.get("site", np.nan)) else esc(demo["site"]))])))
        amy, cl = num(demo, "amyloid_status"), num(demo, "CL")
        cards.append(("Amyloid and APOE", dl([
            ("Status", None if amy is None else ("<b class='hi'>Aβ+</b>" if amy == 1 else "Aβ−")),
            ("Centiloid", None if cl is None else f"{cl:.0f}" + (" <span class='muted'>(Aβ+ cut-off 24.4)</span>")),
            ("APOE ε4", None if apoe is None else ("carrier" if apoe == 1 else "non-carrier")),
        ])))

    reads, _ = vote_summary(votes)
    vr = num(summ, "visual_read") if summ is not None else num(demo, "visual_read")
    p = num(summ, "P_positive")
    if reads or vr is not None or p is not None:
        pills = "".join(f"<span class='pill {'pos' if r else 'neg'}'>Reader {i} <b>{'+' if r else '−'}</b></span>"
                        for i, r in enumerate(reads, 1))
        items = [("Visual read", None if vr is None else ("<b class='hi'>positive</b>" if vr == 1 else "negative")),
                 ("Model", None if p is None else f"{'positive' if p >= 0.5 else 'negative'} "
                                                  f"<span class='muted'>(P(+) = {p:.2f}, cut-off 0.5)</span>")]
        cards.append(("Visual read and model", (f"<div class='pills'>{pills}</div>" if pills else "") + dl(items)))

    if demo is not None:
        vals = [(lab, num(demo, col), cut) for col, lab, cut in CENTAUR if num(demo, col) is not None]
        if vals:
            lo, hi = 0.8, max(2.2, max(v for _, v, _ in vals) * 1.05)
            pct = lambda v: 100 * (min(max(v, lo), hi) - lo) / (hi - lo)
            bars = "".join(
                f"<div class='sbar'><span class='slab'>{lab}</span><span class='strack'>"
                f"<span class='sfill {'above' if v >= cut else ''}' style='width:{pct(v):.1f}%'></span>"
                f"<span class='scut' style='left:{pct(cut):.1f}%' title='CTRz 2 = SUVR {cut:.2f}'></span></span>"
                f"<span class='sval'>{v:.2f}</span></div>" for lab, v, cut in vals)
            cards.append(("Regional tau SUVR (CenTauR)", bars + "<div class='muted small'>White tick = CTRz 2 "
                          "cut-off for that region (SUVR 1.29–1.35); orange bar = above it. Whole-scan region averages, "
                          "so a focal spot can be missed.</div>"))
    if not cards:
        return ""
    # every card starts closed so nothing biases the read; open one at a time, or all
    return ("<section id='info'><div class='sechrow'><h2 class='sech'>About this scan</h2>"
            "<button class='btn' id='infoall'>Open all</button></div><div class='cards'>"
            + "".join(f"<details class='card ic'><summary><h3>{t}</h3><span class='reveal'></span></summary>"
                      f"<div class='icb'>{body}</div></details>" for t, body in cards) + "</div></section>")


def header_chips(row, set_name: str, vtext: str = "") -> str:
    chips = [f"<span class='chip'>{set_name}</span>"] if set_name else []
    if row is None:
        return "".join(chips)
    vr, p = row.get("visual_read", np.nan), row.get("P_positive", np.nan)
    read = None if pd.isna(vr) else int(vr == 1)
    model = None if pd.isna(p) else int(p >= 0.5)
    if read is not None:
        chips.append(f"<span class='chip'>Visual read {'+' if read else '−'}"
                     + (f" <span class='dim'>{vtext.split(' ·')[0].replace(' readers said positive', '')}</span>" if vtext else "")
                     + "</span>")
    if model is not None:
        chips.append(f"<span class='chip'>Model {'+' if model else '−'} <span class='dim'>P(+) = {p:.2f}</span></span>")
    if read is not None and model is not None:
        chips.append("<span class='chip agree'>Model and read agree</span>" if read == model else
                     f"<span class='chip disagree'>Model {'+' if model else '−'} / Read {'+' if read else '−'}</span>")
    return "".join(chips)


def temporal_guide(path: Path):
    """The quadrants guide on the 2 mm MNI grid, from the FDA region map: front / back tint (temporal-lobe slices,
    inside the brain) and dashed lines at the map's crosshairs. y_cross = front edge of ALT (ALT = y >= y_cross),
    x_cross = inner edge of the lateral temporal regions (|x| >= x_cross), as plot_fda_regions.py builds them."""
    img = nib.load(path)
    lab = np.asarray(img.dataobj).astype(np.int16)
    mm = lambda m: nib.affines.apply_affine(img.affine, np.argwhere(m))
    alt, lateral, temporal = mm(lab == 5), mm(np.isin(lab, (1, 5))), mm(np.isin(lab, TEMPORAL))
    if not (len(alt) and len(lateral)):
        raise SystemExit(f"{path.name}: no ALT / PLT voxels (values 5 / 1), not a plot_fda_regions.py map?")
    y_cross, x_cross = float(np.round(alt[:, 1].min())), float(np.round(np.abs(lateral[:, 0]).min()))
    z_lo, z_hi = temporal[:, 2].min(), temporal[:, 2].max()
    i, j, k = np.indices(MNI_SHAPE)
    xyz = nib.affines.apply_affine(MNI_2MM_RAS, np.stack([i, j, k], -1))
    inside = brain_mask(MNI_SHAPE, MNI_2MM_RAS, 0) & (xyz[..., 2] >= z_lo) & (xyz[..., 2] <= z_hi)
    front, back = inside & (xyz[..., 1] >= y_cross), inside & (xyz[..., 1] < y_cross)
    # one voxel plane nearest each crosshair; dashed 4 mm on / 4 mm off along the slice (i + k, j + k: dashes in
    # axial and in sagittal / coronal slices alike)
    j0 = int(np.argmin(np.abs(xyz[0, :, 0, 1] - y_cross)))
    i0 = [int(np.argmin(np.abs(xyz[:, 0, 0, 0] - sx * x_cross))) for sx in (-1, 1)]
    lines = np.zeros(MNI_SHAPE, bool)
    lines[:, j0, :] = ((i[:, j0, :] + k[:, j0, :]) // 2) % 2 == 0
    for ii in i0:
        lines[ii] |= ((j[ii] + k[ii]) // 2) % 2 == 0
    lines &= binary_dilation(inside, iterations=1)
    return front, back, lines, y_cross, x_cross


def centaur_layers(folder: Path) -> list:
    """The CenTauR masks found in folder, on the 2 mm MNI grid: [(name, mask, colour), ...]."""
    target = nib.Nifti1Image(np.zeros(MNI_SHAPE, np.int8), MNI_2MM_RAS)
    out = []
    for name, fname, colour in CENTAUR_ROIS:
        if not (folder / fname).exists():
            print(f"[centaur] {fname} not in {folder} - left out")
            continue
        m = image.resample_to_img(nib.load(folder / fname), target, interpolation="nearest", force_resample=True,
                                  copy_header=True).get_fdata() > 0.5
        out.append((name, m, colour))
    return out


def centaur_toggles(names: list) -> str:
    return ("<div class='rtitle' style='grid-column: 1 / -1'>CenTauR regions of interest (CTRz)</div>"
            + "".join(f"<label><input type='checkbox' data-ctr='{n}' {'checked' if name in CENTAUR_SHOWN_FIRST else ''}>"
                      f"<i style='background:{c}'></i>{name}</label>" for n, (name, c) in enumerate(names, 1)))


def quad_legend(y_cross: float, x_cross: float) -> str:
    sw = lambda c: f"<i class='qsw' style='background:{c}'></i>"
    return (f"<div class='qkey'><span>{sw(QUAD_FRONT)}<b>Front</b> (ALT, AMT): negative signal</span>"
            f"<span>{sw(QUAD_BACK)}<b>Back</b> (PLT, PMT): positive signal</span></div>"
            f"<div>Lines: front / back just behind the brainstem nuclei (y = {y_cross:+.0f} mm), inner / outer "
            f"through the temporal pole (x = ±{x_cross:.0f} mm). Temporal-lobe slices only.</div>")


def region_toggles() -> str:
    groups = [("Raised uptake here = positive", (1, 2, 3)), ("Uptake only here = still negative", (4, 5, 6))]
    out = ""
    for title, ks in groups:
        items = "".join(f"<label><input type='checkbox' data-region='{k}' {'checked' if k in SHOWN_FIRST else ''}>"
                        f"<i style='background:{REGION_COLOURS[k - 1]}'></i>{REGION_NAMES[k - 1]}</label>" for k in ks)
        out += f"<div class='rgroup'><div class='rtitle'>{title}</div>{items}</div>"
    return out


def main():
    args = parse_args()
    vis_dir = Path(args.vis_dir)
    ids = [int(t) for t in args.ids.split(",")] if args.ids else \
        sorted(int(f.name.split("_")[0]) for f in vis_dir.glob("*_input.nii.gz"))
    if not ids:
        raise SystemExit(f"No <ID>_input.nii.gz in {vis_dir} (runs from before the input was saved need a rerun)")
    out_dir = Path(args.out_dir) if args.out_dir else vis_dir / "viewers"
    out_dir.mkdir(parents=True, exist_ok=True)
    logit = "logit" in vis_dir.name
    set_name = "AVID (external)" if "AVID" in f"{vis_dir.name}/{out_dir.name}" else ""
    summary = pd.read_csv(vis_dir / "summary.csv").set_index("ID") if (vis_dir / "summary.csv").exists() else None
    demo_t, votes_t = by_id(args.demo_csv), by_id(args.votes)
    suvr = suvr_scans(Path(args.pkl_dir), set(ids), Path(args.cbl_mask), args.mask_erode) if args.pkl_dir else {}
    zones_layer = []  # invisible, only for the click readout
    if args.regions:
        zones, z_aff = region_zones(Path(args.regions))
        # onto the 2 mm scan grid: 8x fewer voxels than the 1 mm atlas, loads much faster (e.g. over ThinLinc)
        zones = np.asarray(image.resample_to_img(nib.Nifti1Image(zones.astype(np.int16), z_aff),
                                                 nib.Nifti1Image(np.zeros(MNI_SHAPE, np.int8), MNI_2MM_RAS),
                                                 interpolation="nearest", force_resample=True, copy_header=True).dataobj
                           ).astype(np.int8)
        zones_layer = [{"b64": nifti_b64(zones, MNI_2MM_RAS), "name": "zones.nii.gz", "colormap": "gray",
                        "cal_min": 0.0, "cal_max": 6.0, "opacity": 0.0}]
    in_brain = brain_mask(MNI_SHAPE, MNI_2MM_RAS, 2)
    ext, thumbs = locator(in_brain)
    fda_layers, surfaces, guide_layers, ctr_layers, ctr_names, guide_cross = [], [], [], [], [], None
    if args.regions:
        front, back, lines, y_cross, x_cross = temporal_guide(Path(args.regions))
        guide_cross = {"y": y_cross, "x": x_cross}
        print(f"[guide] quadrant lines at y = {y_cross:g} mm, |x| = {x_cross:g} mm")
        guide_layers = [{"b64": nifti_b64(m.astype(np.uint8), MNI_2MM_RAS), "name": f"{n}.nii.gz", "colormap": n,
                         "cal_min": 0.0, "cal_max": 1.0, "opacity": op, "group": "quad"}
                        for n, m, op in (("qfront", front, QUAD_OPACITY), ("qback", back, QUAD_OPACITY), ("qline", lines, 0.9))]
        if args.centaur_dir:
            ctr = centaur_layers(Path(args.centaur_dir))
            ctr_names = [(n, c) for n, _, c in ctr]
            ctr_layers = [{"b64": nifti_b64(m.astype(np.uint8), MNI_2MM_RAS), "name": f"ctr{k}.nii.gz",
                           "colormap": f"ctr{k}", "cal_min": 0.0, "cal_max": 1.0, "opacity": 0.6, "group": "ctr",
                           "region": k, "start_hidden": True} for k, (n, m, c) in enumerate(ctr, 1)]
        from nilearn import datasets
        tpl = datasets.load_mni152_template(resolution=2)  # 2 mm: 8x fewer voxels, fast 3D even in software rendering
        t = np.asarray(tpl.dataobj, dtype=np.float32)
        t8 = np.clip(255 * t / np.percentile(t[t > 0], 99.5), 0, 255).astype(np.uint8)  # uint8: keeps the page small
        reg = nib.load(args.regions)
        reg = np.asarray(image.resample_to_img(nib.Nifti1Image(np.asarray(reg.dataobj).astype(np.int16), reg.affine),
                                               tpl, interpolation="nearest", force_resample=True,
                                               copy_header=True).dataobj).astype(np.uint8)
        fda_layers = [{"b64": nifti_b64(t8, tpl.affine), "name": "template.nii.gz", "colormap": "gray",
                       "cal_min": 0.0, "cal_max": 255.0, "opacity": 1.0, "group": "tpl", "start_hidden": True}]
        # one layer per region, so each can be switched on and off
        fda_layers += [{"b64": nifti_b64((reg == k).astype(np.uint8), tpl.affine), "name": f"fda{k}.nii.gz",
                        "colormap": f"fda{k}", "cal_min": 0.0, "cal_max": 1.0, "opacity": REGION_OPACITY,
                        "group": "fda", "region": k, "start_hidden": True} for k in range(1, 7)]
        # 3D view: smooth see-through surfaces (faint brain outline + one per region), as plot_fda_regions.py
        bm = datasets.load_mni152_brain_mask(resolution=2)
        surfaces = [{"name": "Brain", "colour": "#BBBBBB", "opacity": 0.08, "region": 0,
                     **surface_volume(np.asarray(bm.dataobj) > 0, bm.affine, 1.2, step=2)}]
        surfaces += [{"name": REGION_NAMES[k - 1], "colour": REGION_COLOURS[k - 1], "opacity": 0.6, "region": k,
                      **surface_volume(reg == k, tpl.affine, 0.8)} for k in range(1, 7) if (reg == k).any()]
    cmaps = {"reader": reader_colormap(),
             **{f"fda{k}": colormap([(0, c), (255, c)], overlay=True) for k, c in enumerate(REGION_COLOURS, 1)},
             **{f"ctr{k}": colormap([(0, c), (255, c)], overlay=True) for k, (_, c) in enumerate(ctr_names, 1)},
             **{n: colormap([(0, c), (255, c)], overlay=True)
                for n, c in (("qfront", QUAD_FRONT), ("qback", QUAD_BACK), ("qline", "#ffffff"))}}

    for scan_id in ids:
        x_full = on_mni_grid(vis_dir / f"{scan_id}_input.nii.gz")  # whole scan, for the "whole scan" checkbox
        x = x_full * in_brain  # default view: inside the brain only
        maps = {vt: on_mni_grid(vis_dir / f"{scan_id}_occlusion_{vt}.nii.gz")
                for vt in ("pos_vs_neg", "class") if (vis_dir / f"{scan_id}_occlusion_{vt}.nii.gz").exists()}
        head = x[x > 0]
        grey_top = PET_DIM * float(np.percentile(head, 99.5)) if head.size else 1.0

        # left brain
        left, left_note, left_bar = [], "", ""
        if scan_id in suvr:
            s, s_aff, cov = suvr[scan_id]
            s_full = s
            s = s * brain_mask(s.shape, s_aff, 2)
            # same scan? the SUVR (in RAS) should follow the model input closely
            s_ras = np.asarray(nib.as_closest_canonical(nib.Nifti1Image(s, s_aff)).dataobj)
            both = (s_ras > 0) & (x > 0)
            r = float(np.corrcoef(s_ras[both], x[both])[0, 1]) if s_ras.shape == x.shape and both.sum() > 100 else float("nan")
            print(f"[{scan_id}] cerebellum coverage {cov:.2f}, SUVR vs model input r = {r:.2f}"
                  + ("  <-- WARNING: low, check the IDs / pkl_dir" if not r > 0.8 else "")
                  + ("  <-- WARNING: cerebellum mostly outside the scan" if cov < 0.5 else ""))
            left.append({"b64": nifti_b64(s.astype(np.float32), s_aff), "name": "suvr.nii.gz", "colormap": "reader",
                         "cal_min": 0.0, "cal_max": SUVR_TOP, "opacity": 1.0})
            left.append({"b64": nifti_b64(s_full.astype(np.float32), s_aff), "name": "suvr_full.nii.gz", "colormap": "reader",
                         "cal_min": 0.0, "cal_max": SUVR_TOP, "opacity": 1.0, "toggle": "whole", "start_hidden": True})
            left_title, left_sub = "Reader view", "SUVR (÷ whole cerebellum) in the readers' colour scale"
            ticks = [(0, "0")] + [(round(e * 100, 1), f"{e * SUVR_TOP:.2f}") for e in BAND_EDGES]
            left_bar = ("<div class='vbar'><div class='vgrad' style='background:" + reader_gradient_css() + "'></div>"
                        "<div class='vticks'>" + "".join(f"<span style='bottom:{b}%'>{t}</span>" for b, t in ticks)
                        + "</div><div class='vlabel'>SUVR</div></div>")
            left_note = "Grey = below 1.65 × cerebellum, the readers' threshold for raised uptake. Colours = above it."
        else:
            left.append({"b64": nifti_b64(x, MNI_2MM_RAS), "name": "input_heat.nii.gz", "colormap": "inferno",
                         "cal_min": 0.0, "cal_max": grey_top / PET_DIM, "opacity": 1.0})
            left.append({"b64": nifti_b64(x_full, MNI_2MM_RAS), "name": "input_heat_full.nii.gz", "colormap": "inferno",
                         "cal_min": 0.0, "cal_max": grey_top / PET_DIM, "opacity": 1.0, "toggle": "whole", "start_hidden": True})
            left_title, left_sub = "Tau", "Model input (scaled 0–1 per scan, not SUVR)"
            left_note = "No readers' colour scale: run with --pkl_dir and --cbl_mask for the SUVR view."
        left += zones_layer

        # right brain
        right = [{"b64": nifti_b64(x, MNI_2MM_RAS), "name": "input.nii.gz", "colormap": "gray",
                  "cal_min": 0.0, "cal_max": grey_top, "opacity": 1.0},
                 {"b64": nifti_b64(x_full, MNI_2MM_RAS), "name": "input_full.nii.gz", "colormap": "gray",  # whole scan
                  "cal_min": 0.0, "cal_max": grey_top, "opacity": 1.0, "toggle": "whole", "start_hidden": True}]
        legend_right, bars = "", ""
        for vt, m in maps.items():
            signed = vt == "pos_vs_neg"
            top = args.color_max or robust_top(m, signed)
            hidden = vt == "class" and "pos_vs_neg" in maps
            lay = {"b64": nifti_b64(occlusion_rgba(m, signed, top), MNI_2MM_RAS), "name": f"{vt}_shown.nii.gz",
                   "opacity": 1.0, "toggle": vt, "start_hidden": hidden}
            values = {"b64": nifti_b64(m, MNI_2MM_RAS), "name": f"{vt}.nii.gz", "colormap": "gray",  # never shown,
                      "cal_min": 0.0, "cal_max": 1.0, "opacity": 0.0}                              # click readout only
            if signed:
                unit = "log-odds" if logit else "probability"
                bars += vbar(faded_css(NEG, 50, 0) + faded_css(POS, 50, 100),
                             [(100, f"+{top:.3g}"), (50, "0"), (0, f"−{top:.3g}")], f"pull to + / − ({unit})", vt)
                legend_right += (f"<div class='occ' data-for='{vt}'>Occlusion: hide a small block, see how the model "
                                 "changes. <b class='pos'>Red→yellow</b>: this area pushes it towards positive. "
                                 "<b class='neg'>Blue→cyan</b>: towards negative. Fainter = weaker.</div>")
            else:
                unit = "log-odds" if logit else "probability"
                bars += vbar(faded_css(WARM, 0, 100), [(100, f"{top:.3g}"), (0, "0")],
                             f"support for its call ({unit})", vt)
                legend_right += (f"<div class='occ' data-for='{vt}'>Class map: <b class='pos'>red→yellow</b> = this "
                                 "area supports the model's own call (+ or −). Fainter = weaker.</div>")
            right += [lay, values]

        # third brain: this scan in grey under the reading guide, then template + FDA regions, quadrants, CenTauR
        third = ([{"b64": nifti_b64(x, MNI_2MM_RAS), "name": "scan_grey.nii.gz", "colormap": "gray",
                   "cal_min": 0.0, "cal_max": grey_top, "opacity": 1.0, "group": "scan"}]
                 + fda_layers + guide_layers + ctr_layers) if fda_layers else []
        row = summary.loc[scan_id] if summary is not None and scan_id in summary.index else None
        vtext = vote_summary(row_of(votes_t, scan_id))[1]
        info = info_section(row_of(demo_t, scan_id), row_of(votes_t, scan_id), row, args.female_code)
        first = "pos_vs_neg" if "pos_vs_neg" in maps else "class"
        toggles = ("<div class='group'><span class='glabel'>Occlusion</span><span class='seg' id='maps'>"
                   + "".join(f"<button data-map='{vt}' class='{'on' if vt == first else ''}'>"
                             f"{'+ / −' if vt == 'pos_vs_neg' else 'Class map'}</button>" for vt in maps)
                   + "<button data-map='off'>Off</button></span></div>") if maps else ""
        toggles += ("<div class='group'><label title='The readers saw the whole head, so off-target signal outside the "
                    "brain shows as such'><input type='checkbox' data-toggle='whole'> Whole head</label></div>")
        # reader-scale bands for the live SUVR swatch: [lowest SUVR of the band, colour]
        suvr_bands = [[round(BAND_EDGES[i] * SUVR_TOP, 3), c] for i, c in enumerate(BAND_COLOURS)]
        data = {"surfaces": surfaces, "suvrBands": suvr_bands, "cmaps": cmaps, "L": left, "R": right, "F": third, "guideCross": guide_cross,
                "ctrNames": [n for n, _ in ctr_names], "ext": ext, "thumbs": thumbs,
                "jumps": jump_targets(maps, in_brain),
                "regionNames": REGION_NAMES, "regionStatus": REGION_STATUS}
        page = TEMPLATE
        for k, v in {"__TITLE__": f"Scan {scan_id}", "__CHIPS__": header_chips(row, set_name, vtext), "__INFO__": info,
                     "__TOGGLES__": toggles, "__LEFT_TITLE__": left_title, "__LEFT_SUB__": left_sub,
                     "__LEFT_BARS__": left_bar, "__LEFT_LEGEND__": left_note, "__RIGHT_BARS__": bars,
                     "__RIGHT_LEGEND__": legend_right or "No occlusion map for this scan.",
                     "__FDA_DISPLAY__": "" if fda_layers else "hidden", "__REGION_TOGGLES__": region_toggles(),
                     "__CTR_TOGGLES__": centaur_toggles(ctr_names), "__CTR_BUTTON__":
                         "<button data-guide='ctr'>CenTauR</button>" if ctr_names else "",
                     "__QUAD_LEGEND__": quad_legend(guide_cross["y"], guide_cross["x"]) if guide_cross else "",
                     "__NIIVUE__": NIIVUE, "__PLOTLY__": PLOTLY, "__DATA__": json.dumps(data)}.items():
            page = page.replace(k, v)
        out = out_dir / f"{scan_id}_viewer.html"
        out.write_text(page, encoding="utf-8")
        print(f"[save] {out} ({out.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · case viewer</title>
<style>
  :root { --bg: #0d1117; --panel: #161b22; --raised: #1f2631; --line: #2d3644; --text: #e6edf3; --muted: #9aa5b1;
          --accent: #4c8dff; --cross: #46e05a;
          /* brains: as tall as 1.2 x their width, but the page should fit the window (never below 260 px) */
          --brain-max: max(260px, calc(100vh - 440px));  /* leaves room for the FDA checkboxes below */ }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--text);
               font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  #app { padding: 12px 16px 20px; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; margin-bottom: 10px; }
  h1 { font-size: 19px; font-weight: 650; margin: 0 6px 0 0; }
  .chip { padding: 2px 10px; border-radius: 999px; font-size: 13px; background: var(--raised);
          border: 1px solid var(--line); white-space: nowrap; }
  .chip .dim { color: var(--muted); margin-left: 4px; }
  .chip.agree { border-color: #2c6e3d; color: #86e3a4; }
  .chip.disagree { border-color: #8a5a12; color: #ffc56e; }
  #status { color: var(--muted); font-size: 13px; margin-left: auto; }
  #readout:not(:empty) + #status { margin-left: 0; } #status:empty { display: none; }
  #status.err { color: #ff8a80; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
  #toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; padding: 8px 12px; }
  .group { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }
  .glabel { color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: .05em; }
  .seg { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
  .seg button { background: transparent; color: var(--text); border: 0; border-right: 1px solid var(--line);
                padding: 4px 11px; font: inherit; font-size: 13px; cursor: pointer; }
  .seg button:last-child { border-right: 0; }
  .seg button:hover { background: var(--raised); }
  .seg button.on { background: var(--accent); color: #fff; }
  .btn { background: var(--raised); color: var(--text); border: 1px solid var(--line); border-radius: 6px;
         padding: 4px 10px; font: inherit; font-size: 13px; cursor: pointer; white-space: nowrap; }
  .btn:hover { border-color: #46546a; }
  .btn.pos { border-color: #7a2b18; } .btn.neg { border-color: #1d3f7a; }
  label { cursor: pointer; white-space: nowrap; font-size: 13px; }
  input[type=checkbox] { accent-color: var(--accent); vertical-align: -2px; }
  #slicegroup { flex: 1 1 380px; flex-wrap: nowrap; }
  #slicegroup .end { color: var(--muted); font-size: 12px; width: 38px; text-align: center; flex: none; }
  input[type=range] { flex: 1; min-width: 90px; accent-color: var(--accent); }
  #zoom { flex: none; width: 96px; min-width: 0; }
  #zoomtext { font-size: 13px; font-variant-numeric: tabular-nums; width: 34px; }
  #slicetext { font-size: 13px; font-variant-numeric: tabular-nums; min-width: 86px; flex: none; }
  #locator { position: relative; height: 54px; flex: none; }
  #locator img { height: 54px; display: block; border-radius: 3px; image-rendering: auto; }
  #locator .line { position: absolute; background: var(--cross); box-shadow: 0 0 2px #000; }
  #readout { margin-left: auto; font-size: 13px; font-variant-numeric: tabular-nums; }  /* position, in the header */
  #readout:empty { display: none; }
  #toolbar { margin-bottom: 10px; }
  #readout .k { color: var(--muted); margin-right: 6px; }
  #readout .hint, .pval .hint { color: var(--muted); }
  .pval { display: flex; align-items: baseline; flex-wrap: wrap; gap: 2px 10px; padding: 7px 12px; min-height: 36px;
          border-bottom: 1px solid var(--line); font-size: 13px; font-variant-numeric: tabular-nums; }
  .pval .k { color: var(--muted); }
  .pval b { font-size: 15px; font-weight: 600; }
  .pval .sw { width: 13px; height: 13px; border-radius: 3px; border: 1px solid #56606e; align-self: center; }
  .pval .up { color: #ff9a3c; } .pval .down { color: #5fb4ff; } .pval .note { color: var(--muted); font-size: 12.5px; }
  #panes { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 330px), 1fr)); gap: 10px;
           align-items: start; }
  .pane { overflow: hidden; display: flex; flex-direction: column; }
  .pane[hidden] { display: none; }
  .phead { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; padding: 8px 12px;
           border-bottom: 1px solid var(--line); min-height: 58px; }
  .phead h2 { font-size: 14.5px; font-weight: 600; margin: 0; }
  .phead .sub { color: var(--muted); font-size: 12.5px; }
  .body { display: flex; aspect-ratio: 5 / 6; max-height: var(--brain-max); min-height: 260px; background: #000; }
  .cv { flex: 1; min-width: 0; position: relative; }
  .cv canvas { display: block; outline: none; }
  #plot3d { position: absolute; inset: 0; background: #000; }
  .side { width: 86px; flex: none; position: relative; }
  .vbar { position: absolute; top: 26px; bottom: 26px; left: 8px; right: 0; }
  .vgrad { position: absolute; left: 0; top: 0; bottom: 0; width: 13px; border-radius: 2px; }
  .vticks span { position: absolute; left: 18px; transform: translateY(50%); font-size: 11px; color: #c3cad3;
                 font-variant-numeric: tabular-nums; }
  .vlabel { position: absolute; left: 62px; top: 50%; transform: translate(-50%, -50%) rotate(-90deg);
            white-space: nowrap; font-size: 11px; color: var(--muted); }
  .legend { padding: 8px 12px 10px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted); }
  .legend b.pos { color: #ffb347; font-weight: 600; } .legend b.neg { color: #6fb6ff; font-weight: 600; }
  .gsec[hidden] { display: none; }
  .qkey { display: flex; flex-wrap: wrap; gap: 2px 16px; margin-bottom: 4px; color: var(--text); }
  .qsw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
  #guide { flex: none; } #guide button { padding: 4px 7px; font-size: 12px; white-space: nowrap; }
  #fdapane .phead { flex-wrap: wrap; }  /* very narrow pane: the choice goes under the title */
  .regions { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; }  /* the two groups side by side */
  .rtitle { font-size: 12px; font-weight: 600; margin-bottom: 3px; }
  .regions label { display: flex; align-items: baseline; color: var(--text); white-space: normal; padding: 1px 0;
                   font-size: 12.5px; line-height: 1.35; }  /* a wrapped name lines up after the colour square */
  .regions input { flex: none; margin: 0; align-self: center; }
  .regions i { flex: none; width: 10px; height: 10px; border-radius: 2px; margin: 0 6px 0 5px; align-self: center; }
  #info { margin-top: 14px; }
  .sech { font-size: 15px; font-weight: 600; margin: 0 0 8px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: 10px; }
  .sechrow { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 14px; margin-bottom: 8px; }
  .sechrow .sech { margin: 0; } .sechrow .muted { font-size: 12.5px; } .sechrow .btn { margin-left: auto; }
  .cards { align-items: start; }
  details.ic { margin: 0; padding: 0; font-size: inherit; color: var(--text); }
  details.ic summary { list-style: none; display: flex; align-items: center; justify-content: space-between;
                       padding: 10px 14px; font-weight: normal; }
  details.ic summary::-webkit-details-marker { display: none; }
  details.ic summary:hover { background: var(--raised); border-radius: 8px; }
  .ic h3 { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .05em;
           margin: 0; }
  .ic .reveal { font-size: 12px; color: var(--accent); } .ic .reveal::after { content: "Show ▾"; }
  details.ic[open] .reveal::after { content: "Hide ▴"; }
  .icb { padding: 0 14px 12px; }
  .ic dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 14px; margin: 0; font-size: 13.5px; }
  .ic dt { color: var(--muted); } .ic dd { margin: 0; }
  .muted { color: var(--muted); } .small { font-size: 12px; margin-top: 8px; }
  b.hi { color: #ffc56e; font-weight: 600; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 9px; }
  .pill { font-size: 12.5px; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); white-space: nowrap; }
  .pill.pos { border-color: #8a5a12; background: #2a2112; } .pill.neg { background: var(--raised); }
  .sbar { display: grid; grid-template-columns: 118px 1fr 40px; align-items: center; gap: 8px; margin: 5px 0;
          font-size: 13px; }
  .slab { color: var(--muted); } .sval { text-align: right; font-variant-numeric: tabular-nums; }
  .strack { position: relative; height: 10px; background: var(--raised); border-radius: 5px; }
  .sfill { position: absolute; left: 0; top: 0; bottom: 0; background: #5f7896; border-radius: 5px; }
  .sfill.above { background: #e8963a; }
  .scut { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #fff; }
  details { margin-top: 10px; padding: 8px 12px; font-size: 13px; color: var(--muted); }
  details summary { cursor: pointer; color: var(--text); font-weight: 600; }
  details ul { margin: 6px 0 2px; padding-left: 18px; } details li { margin: 3px 0; }
  details + details { margin-top: 6px; }
</style></head>
<body><div id="app">
  <header><h1>__TITLE__</h1>__CHIPS__<span id="readout"></span><span id="status">Loading…</span></header>

  <div id="toolbar" class="card">
    <div class="group"><span class="glabel">Plane</span>
      <span class="seg" id="views"><button data-view="0" class="on">Axial</button><button data-view="1">Coronal</button><button data-view="2">Sagittal</button><button data-view="3">All three</button></span></div>
    <div class="group" id="slicegroup"><span class="glabel">Slice</span>
      <div id="locator" title="Where the slice is"><img alt=""><div class="line"></div></div>
      <button class="btn" id="prev" title="One slice back (2 mm)">‹</button>
      <span class="end" id="end0"></span><input type="range" id="slider" step="2" aria-label="Slice position"><span class="end" id="end1"></span>
      <button class="btn" id="next" title="One slice on (2 mm)">›</button>
      <span id="slicetext"></span></div>
    <div class="group"><span class="glabel">Zoom</span>
      <input type="range" id="zoom" min="1" max="5" step="0.1" value="1" aria-label="Zoom"><span id="zoomtext">1.0×</span></div>
    __TOGGLES__
    <div class="group" id="jumps"><span class="glabel">Go to</span></div>
    <div class="group"><button class="btn" id="reset" title="Undo zoom and panning">Reset view</button></div>
  </div>


  <div id="panes">
    <section class="pane card"><div class="phead"><div><h2>__LEFT_TITLE__</h2><div class="sub">__LEFT_SUB__</div></div></div>
      <div class="body"><div class="cv"><canvas id="glL" tabindex="0"></canvas></div><div class="side">__LEFT_BARS__</div></div>
      <div class="pval" id="valL"><span class="hint">Click a spot to see the SUVR there.</span></div>
      <div class="legend">__LEFT_LEGEND__</div></section>
    <section class="pane card"><div class="phead"><div><h2>Model view</h2><div class="sub">Model input with its occlusion map</div></div></div>
      <div class="body"><div class="cv"><canvas id="glR" tabindex="0"></canvas></div><div class="side">__RIGHT_BARS__</div></div>
      <div class="pval" id="valR"><span class="hint">Click a spot to see the occlusion value there.</span></div>
      <div class="legend">__RIGHT_LEGEND__</div></section>
    <section class="pane card" id="fdapane" __FDA_DISPLAY__><div class="phead"><div><h2>Reading guide</h2><div class="sub" id="guidesub"></div></div>
      <span class="seg" id="guide"><button data-guide="quad" class="on">Quadrants</button><button data-guide="fda">FDA</button><button data-guide="fda3d">FDA 3D</button>__CTR_BUTTON__</span></div>
      <div class="body"><div class="cv"><canvas id="glF" tabindex="0"></canvas><div id="plot3d" hidden></div></div><div class="side"></div></div>
      <div class="pval" id="valF"><span class="hint">Click a spot to see where it is.</span></div>
      <div class="legend gsec" data-for="quad">__QUAD_LEGEND__</div>
      <div class="legend regions gsec" data-for="fda" hidden>__REGION_TOGGLES__</div>
      <div class="legend regions gsec" data-for="ctr" hidden>__CTR_TOGGLES__</div></section>
  </div>

  __INFO__
  <details class="card"><summary>How to use</summary><ul>
    <li><b>Move through the brain</b> by scrolling on a brain (the slider follows), with the slider, or with the ‹ › buttons. The little picture next to the slider shows where the slice is.</li>
    <li><b>Click</b> a spot to see its value under each brain (SUVR, occlusion, quadrant or region); its position shows at the top right. All brains follow the same spot (green cross).</li>
    <li><b>Zoom</b> with the zoom slider or by pinching on a trackpad (ctrl + scroll with a mouse); zoom centres on the green cross. <b>Pan</b> by right-dragging; <i>Reset view</i> undoes both.</li>
    <li><b>Go to</b> jumps to the spot where hiding the scan changed the model's output most.</li>
    <li><b>Reading guide</b>: <i>Quadrants</i>, <i>FDA</i>, <i>FDA 3D</i> or <i>CenTauR</i> above the third brain. In <i>FDA 3D</i>, drag to turn the brain and scroll to zoom; the green dot is the current spot.</li></ul></details>
  <details class="card"><summary>About these views</summary><ul>
    <li><b>Reader view</b> imitates the readers' display: SUVR divided by the scan's whole-cerebellum mean, grey below 1.65 × cerebellum and coloured bands above, scale top 5.89. The readers used a hand-traced cerebellum on their own reoriented images (and white for low values); here it is the Centiloid cerebellum mask in MNI space, so it is close to what they saw, not identical.</li>
    <li><b>Occlusion</b>: each small block of the scan is hidden in turn and the change in the model's output is recorded there. Colours are scaled to this scan's 99th percentile.</li>
    <li><b>Quadrants</b>: the temporal lobe quadrants guide of the TAUVID label, drawn after Karagianni et al. 2026 (Fig. 1B), on this scan in grey. Front (anterolateral ALT, anteromesial AMT) green, back (posterolateral PLT, posteromesial PMT) red. The label counts raised uptake in PLT (with occipital or parietal / precuneus) as positive; uptake only in ALT, mesial temporal and / or frontal stays negative.</li>
    <li><b>CenTauR</b>: the CenTauR regions of interest behind the regional SUVRs in <i>About this scan</i> (colours as Karagianni et al. 2026, Fig. 1A). A quantitative measure, not the read rule.</li>
    <li><b>FDA read regions</b>: an atlas version (Desikan-Killiany, temporal lobe split with the label's crosshairs) of the regions named in the TAUVID label. The label itself gives no exact borders. The temporal lobe is split as the label says: front / back just behind the brainstem nuclei (substantia nigra, red nucleus), inner / outer through the widest part of the temporal pole. A read is positive with raised uptake in posterolateral temporal, occipital or parietal / precuneus cortex, in either hemisphere. Raised uptake only in frontal, anterolateral temporal and / or mesial temporal is still negative; alongside a positive region it does not change the read.</li>
    <li>Only uptake in the cortex counts for the read, not white matter or signal outside the brain.</li></ul></details>
</div>
<script type="module">
const D = __DATA__;
const statusEl = document.getElementById("status");
let Niivue;
try { ({ Niivue } = await import("__NIIVUE__")); }
catch (e) { statusEl.textContent = "Could not load the viewer library (this page needs internet once)."; statusEl.className = "err"; throw e; }

const toUrl = (b64) => URL.createObjectURL(new Blob([Uint8Array.from(atob(b64), c => c.charCodeAt(0))]));
let wheelHandler = null;  // set once all brains are loaded
const makeViewer = async (id, layers, opts) => {
  // isNearestInterpolation: each 2 mm voxel one flat block, like the occlusion PNGs (no blur between voxels)
  const nv = new Niivue({ backColor: [0, 0, 0, 1], isColorbar: false, isOrientCube: false, crosshairColor: [0.27, 0.88, 0.35, 1],
                          dragAndDropEnabled: false, isNearestInterpolation: true, multiplanarShowRender: 0, ...opts });
  // the page handles the wheel (see "scrolling and zoom"); until everything has loaded it does nothing, so a scroll
  // while loading neither zooms nor moves (NiiVue would zoom). Capture listener on the canvas: runs before NiiVue's.
  document.getElementById(id).addEventListener("wheel", (e) => {
    if (!wheelHandler) { e.stopImmediatePropagation(); return; }
    wheelHandler(nv, e);
  }, { capture: true, passive: false });
  await nv.attachTo(id);
  nv.opts.dragMode = nv.dragModes.pan;  // right-drag pans (NiiVue's default changes the contrast = the colour scale)
  for (const [name, cm] of Object.entries(D.cmaps)) nv.addColormap(name, cm);
  await nv.loadVolumes(layers.map(l => {
    const v = { url: toUrl(l.b64), name: l.name, opacity: l.start_hidden ? 0 : l.opacity };
    if (l.colormap) v.colormap = l.colormap;  // colour volumes (occlusion) bring their own colours
    return v;
  }));
  layers.forEach((l, i) => { if (l.cal_min !== undefined) { nv.volumes[i].cal_min = l.cal_min; nv.volumes[i].cal_max = l.cal_max; } });
  nv.updateGLVolume();
  nv.setSliceType(0);  // axial, like the readers
  return nv;
};
const L = await makeViewer("glL", D.L), R = await makeViewer("glR", D.R);
L.syncWith(R, { "2d": true }); R.syncWith(L, { "2d": true });  // zoom and pan together
const F = D.F.length ? await makeViewer("glF", D.F, { isNearestInterpolation: false, multiplanarShowRender: 2, show3Dcrosshair: true }) : null;
const all = [L, R, F].filter(Boolean);
statusEl.textContent = "";

// ---- position: one spot (in MNI mm) shared by all brains ----
let view = 0, fdaMode = "slices", guide = "quad", busy = false, moveDot = () => {};  // moveDot: set by the 3D view
const mmOf = (nv) => Array.from(nv.frac2mm(nv.scene.crosshairPos)).slice(0, 3);
const goTo = (mm, from = null) => {
  if (busy) return; busy = true;
  for (const nv of all) if (nv !== from) { nv.scene.crosshairPos = nv.mm2frac(mm);
    if (!(nv === F && fdaMode === "3d")) nv.drawScene(); }  // the hidden FDA canvas need not draw in 3D
  busy = false; update();
};
// scrolling and the slider ask for many positions a second; draw only the latest, once per screen frame, so slow
// (software) graphics as in ThinLinc stay responsive - a busy page also makes Firefox scroll the page instead
let pendingMm = null;
const goSoon = (mm) => { const first = !pendingMm; pendingMm = mm;
  if (first) requestAnimationFrame(() => { const m = pendingMm; pendingMm = null; goTo(m); }); };
for (const nv of all) nv.onLocationChange = () => { if (!busy) goTo(mmOf(nv), nv); };

// ---- slice slider ----
const AX = { 0: 2, 1: 1, 2: 0, 3: 2 };  // view -> axis it moves through (All three: the axial slider)
const AXINFO = [{ name: "x", ends: ["Left", "Right"], thumb: "ax" }, { name: "y", ends: ["Back", "Front"], thumb: "sag" },
                { name: "z", ends: ["Bottom", "Top"], thumb: "sag" }];
const slider = document.getElementById("slider"), line = document.querySelector("#locator .line"),
      thumb = document.querySelector("#locator img");
const sgn = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(0);
const setupSlider = () => {
  const a = AX[view], info = AXINFO[a], [lo, hi] = D.ext[info.name];
  slider.min = lo; slider.max = hi;
  document.getElementById("end0").textContent = info.ends[0];
  document.getElementById("end1").textContent = info.ends[1];
  thumb.src = "data:image/png;base64," + D.thumbs[info.thumb];
  update();
};
const placeLine = (a, v) => {
  const [lo, hi] = D.ext[AXINFO[a].name], f = Math.min(Math.max((v - lo) / (hi - lo), 0), 1) * 100;
  // sagittal picture: back on the left, top at the top (like NiiVue); axial picture: left on the left
  const s = line.style;
  if (a === 2) Object.assign(s, { top: `calc(${100 - f}% - 1px)`, left: 0, width: "100%", height: "2px" });
  else Object.assign(s, { left: `calc(${f}% - 1px)`, top: 0, width: "2px", height: "100%" });
};
slider.oninput = () => { const mm = pendingMm ?? mmOf(L); mm[AX[view]] = +slider.value; goSoon(mm); };
const step = (d) => { slider.value = +slider.value + 2 * d; slider.oninput(); };
document.getElementById("prev").onclick = () => step(-1);
document.getElementById("next").onclick = () => step(1);

// ---- values at the cursor ----
const fmt = (v) => (Math.abs(v) >= 0.1 ? v.toFixed(2) : v.toPrecision(2));
const val = (nv, name) => { const v = nv.volumes.find(v => v.name === name); if (!v) return null;
  return v.getValue(...v.mm2vox(mmOf(nv)), v.frame4D); };
const item = (k, v) => `<span><span class="k">${k}</span>${v}</span>`;
let clicked = false;
for (const id of ["glL", "glR", "glF"]) document.getElementById(id).addEventListener("pointerdown", () => { clicked = true; });
const update = () => {
  const mm = mmOf(L), a = AX[view];
  slider.value = mm[a]; placeLine(a, mm[a]);
  document.getElementById("slicetext").textContent = `${AXINFO[a].name} = ${sgn(mm[a])} mm`;
  moveDot(mm);
  if (!clicked) return;
  const side = mm[0] < -1 ? "left" : mm[0] > 1 ? "right" : "midline";
  document.getElementById("readout").innerHTML =
    item("Position", `${side} · x ${sgn(mm[0])}, y ${sgn(mm[1])}, z ${sgn(mm[2])} mm`);
  // each brain's own value, under that brain
  const put = (id, html) => { const el = document.getElementById(id); if (el && html !== null) el.innerHTML = html; };
  const s = val(L, "suvr_full.nii.gz");
  // swatch = the reader-scale colour at this value (grey ramp below 1.65, the band colour above)
  const swatch = (v) => { const b = D.suvrBands.filter(([lo]) => v >= lo).pop(); if (b) return b[1];
    const g = Math.round(200 * Math.min(Math.max(v / D.suvrBands[0][0], 0), 1)); return `rgb(${g},${g},${g})`; };
  put("valL", s === null ? null : `<span class="k">SUVR</span><span class="sw" style="background:${swatch(s)}"></span><b>${s.toFixed(2)}</b>` +
    `<span class="note">× cerebellum · ${s >= 1.65 ? "above" : "below"} the readers' 1.65</span>`);
  const pn = val(R, "pos_vs_neg.nii.gz"), c = val(R, "class.nii.gz");
  if (mapOn === "off") put("valR", `<span class="hint">Occlusion map off.</span>`);
  else if (mapOn === "class" && c !== null) put("valR", `<span class="k">Class map</span><b>${fmt(c)}</b>`);
  else if (pn !== null) put("valR", `<span class="k">Occlusion</span>` +
    `<b class="${pn > 0 ? "up" : pn < 0 ? "down" : ""}">${pn > 0 ? "+" : ""}${fmt(pn)}</b>` +
    `<span class="note">${pn > 0 ? "pulls towards +" : pn < 0 ? "pulls towards −" : "no pull"}</span>`);
  // third brain: where the spot is, in the terms of the guide shown
  const z = val(L, "zones.nii.gz"), k = z === null ? null : Math.round(z);
  if (F && guide === "ctr") {
    const hit = D.ctrNames.filter((n, i) => (val(F, `ctr${i + 1}.nii.gz`) ?? 0) > 0.5);
    put("valF", hit.length ? `<b>${hit.join(", ")}</b><span class="note">CenTauR region${hit.length > 1 ? "s" : ""}</span>`
                           : `<span class="k">Outside the CenTauR regions</span>`);
  } else if (k !== null && guide === "quad") {
    const front = mm[1] >= D.guideCross.y, neg = "uptake only here = still negative";
    const Q = { 1: ["PLT", "posterolateral temporal", "back, outer", D.regionStatus[1]],
                5: ["ALT", "anterolateral temporal", "front, outer", neg],
                6: front ? ["AMT", "anteromesial temporal", "front, inner", neg] : ["PMT", "posteromesial temporal", "back, inner", neg] };
    put("valF", Q[k] ? `<b>${Q[k][0]}</b><span class="note">${Q[k][1]} · ${Q[k][2]} · ${Q[k][3]}</span>`
      : k > 0 ? `<b>${D.regionNames[k - 1]}</b><span class="note">outside the temporal lobe · ${D.regionStatus[k]}</span>`
              : `<span class="k">Outside the read regions</span>`);
  } else if (k !== null) {
    put("valF", k > 0 ? `<b>${D.regionNames[k - 1]}</b><span class="note">${D.regionStatus[k]}</span>`
                      : `<span class="k">Outside the FDA regions</span>`);
  }
};

// ---- buttons ----
const views = document.querySelectorAll("[data-view]");
views.forEach(b => b.onclick = () => {
  view = +b.dataset.view; L.setSliceType(view); R.setSliceType(view);
  if (F && fdaMode === "slices") F.setSliceType(view);
  views.forEach(x => x.classList.toggle("on", x === b)); setupSlider();
});
// 3D FDA view: smooth see-through surfaces drawn by Plotly (loaded the first time 3D is opened), the same look as
// plot_fda_regions.py's page: faint brain outline, regions at 60%, green dot = the current spot
const plotEl = document.getElementById("plot3d");
let plotReady = false, plotLoading = null;
const regionOn = (k) => { const c = document.querySelector(`[data-region="${k}"]`); return !c || c.checked; };
const isoTrace = (sf) => {
  const v = Uint8Array.from(atob(sf.b64), ch => ch.charCodeAt(0)), [ni, nj, nk] = sf.shape, n = v.length;
  const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n);
  for (let i = 0, q = 0; i < ni; i++) for (let j = 0; j < nj; j++) for (let k = 0; k < nk; k++, q++) {
    x[q] = sf.origin[0] + i * sf.spacing[0]; y[q] = sf.origin[1] + j * sf.spacing[1]; z[q] = sf.origin[2] + k * sf.spacing[2]; }
  return { type: "isosurface", x, y, z, value: v, isomin: 127.5, isomax: 255, surface: { count: 1 },
           opacity: sf.opacity, colorscale: [[0, sf.colour], [1, sf.colour]], showscale: false, name: sf.name,
           hoverinfo: "skip", caps: { x: { show: false }, y: { show: false }, z: { show: false } },
           lighting: { ambient: 0.5, diffuse: 0.8, specular: 0.2 }, visible: sf.region === 0 || regionOn(sf.region) };
};
const show3d = async () => {
  if (plotReady) { Plotly.Plots.resize(plotEl); return; }
  if (!plotLoading) plotLoading = (async () => {
    plotEl.innerHTML = '<div class="hint" style="padding:12px">Loading 3D…</div>';
    if (!window.Plotly) await new Promise((ok, fail) => { const sc = document.createElement("script");
      sc.src = "__PLOTLY__"; sc.onload = ok; sc.onerror = fail; document.head.appendChild(sc); });
    plotEl.innerHTML = "";
    const mm = mmOf(L), axis = { visible: false };
    await Plotly.newPlot(plotEl, [...D.surfaces.map(isoTrace),
      { type: "scatter3d", mode: "markers", x: [mm[0]], y: [mm[1]], z: [mm[2]], name: "Current spot", hoverinfo: "skip",
        marker: { size: 5, color: "#45e05a" } }],
      { paper_bgcolor: "#000", showlegend: false, hovermode: false, margin: { l: 0, r: 0, t: 0, b: 0 },  // no hover popup
        scene: { bgcolor: "#000", aspectmode: "data", xaxis: axis, yaxis: axis, zaxis: axis,
                 camera: { eye: { x: -1.25, y: -0.47, z: 0.4 } } } },
      { displaylogo: false, responsive: true, displayModeBar: false });
    plotReady = true;
  })().catch(() => { plotEl.innerHTML = '<div class="hint" style="padding:12px">Could not load the 3D view (needs internet once).</div>'; });
  await plotLoading;
};
let dotTimer = 0;  // redraw the 3D scene once scrolling pauses, not on every slice
moveDot = (mm) => { if (!plotReady || fdaMode !== "3d") return; clearTimeout(dotTimer);
  dotTimer = setTimeout(() => Plotly.restyle(plotEl, { x: [[mm[0]]], y: [[mm[1]]], z: [[mm[2]]] }, [D.surfaces.length]), 250); };
// reading guide: which layers of the third brain show (one GPU upload for all of them)
const SUBS = { quad: "TAUVID temporal lobe quadrants", fda: "FDA regions (atlas approximation)",
               fda3d: "FDA regions (atlas approximation)", ctr: "CenTauR regions of interest" };
const ctrOn = (k) => { const c = document.querySelector(`[data-ctr="${k}"]`); return !!c && c.checked; };
const applyGuide = () => {
  if (!F) return;
  const g = guide === "fda3d" ? "fda" : guide;
  const on = { scan: () => true, tpl: () => g === "fda", quad: () => g === "quad",
               fda: (l) => g === "fda" && regionOn(l.region), ctr: (l) => g === "ctr" && ctrOn(l.region) };
  D.F.forEach((l, i) => { F.volumes[i].opacity = on[l.group](l) ? l.opacity : 0; });
  F.updateGLVolume();
  document.querySelectorAll(".gsec").forEach(sec => sec.hidden = sec.dataset.for !== g);
  document.getElementById("guidesub").textContent = SUBS[guide];
  update();
};
const guideButtons = document.querySelectorAll("[data-guide]");
guideButtons.forEach(b => b.onclick = () => {
  guide = b.dataset.guide; fdaMode = guide === "fda3d" ? "3d" : "slices";
  const in3d = fdaMode === "3d";
  plotEl.hidden = !in3d; F.canvas.style.visibility = in3d ? "hidden" : "";
  if (in3d) show3d(); else F.setSliceType(view);
  guideButtons.forEach(x => x.classList.toggle("on", x === b));
  applyGuide();
});
document.querySelectorAll("[data-region]").forEach(c => c.onchange = () => {
  applyGuide();
  const t = D.surfaces.findIndex(sf => sf.region === +c.dataset.region);
  if (plotReady && t >= 0) Plotly.restyle(plotEl, { visible: c.checked }, [t]);
});
document.querySelectorAll("[data-ctr]").forEach(c => c.onchange = applyGuide);
document.getElementById("reset").onclick = () => { for (const nv of all) nv.setPan2Dxyzmm([0, 0, 0, 1]); showZoom(1); };

// ---- scrolling and zoom ----
// NiiVue zooms on every scroll while right-drag pans, so the page handles the wheel itself (before NiiVue sees it):
// scroll = move through the slices (the slider follows), pinch / ctrl + scroll = zoom. The 3D FDA brain keeps NiiVue's own.
const zoomEl = document.getElementById("zoom"), zoomText = document.getElementById("zoomtext");
const showZoom = (z) => { zoomEl.value = z; zoomText.textContent = `${(+z).toFixed(1)}×`; };
const flat = () => all.filter(nv => nv !== F || fdaMode === "slices");
const setZoom = (z) => {
  z = Math.round(Math.min(Math.max(z, 1), 5) * 10) / 10;  // slider steps of 0.1, so 1.0 is always reachable
  for (const nv of flat()) {
    const p = nv.scene.pan2Dxyzmm, mm = mmOf(nv), ch = p[3] - z;  // keep the green cross where it is on screen
    if (z === 1) { p[0] = 0; p[1] = 0; p[2] = 0; p[3] = 1; } else { p[0] += ch * mm[0]; p[1] += ch * mm[1]; p[2] += ch * mm[2]; p[3] = z; }
    nv.drawScene();
  }
  showZoom(z);
};
zoomEl.oninput = () => setZoom(+zoomEl.value);
const AXIS_OF_TILE = { 0: 2, 1: 1, 2: 0 };  // NiiVue tile type (axial, coronal, sagittal) -> mm axis it moves through
let wheelSum = 0;
wheelHandler = (nv, e) => {
  e.preventDefault(); e.stopImmediatePropagation();
  const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
  if (e.ctrlKey) { setZoom(+zoomEl.value * Math.exp(-dy * 0.01)); return; }
  let a = AX[view];  // All three: the tile under the pointer decides the direction
  if (view === 3) { const r = nv.canvas.getBoundingClientRect(), dpr = nv.uiData.dpr,
                          t = nv.tileIndex(dpr * (e.clientX - r.left), dpr * (e.clientY - r.top));
                    if (t < 0 || !(nv.screenSlices[t].axCorSag in AXIS_OF_TILE)) return;
                    a = AXIS_OF_TILE[nv.screenSlices[t].axCorSag]; }
  let n;  // a mouse notch (one big step) = one slice; trackpads send many small steps: one slice per ~40 px
  if (Math.abs(dy) >= 50) { n = Math.sign(dy); wheelSum = 0; }
  else { wheelSum += dy; n = Math.trunc(wheelSum / 40); if (!n) return; wheelSum -= n * 40; }
  const mm = [...(pendingMm ?? mmOf(L))], [lo, hi] = D.ext[AXINFO[a].name];
  mm[a] = Math.min(Math.max(mm[a] - 2 * Math.sign(n) * Math.min(Math.abs(n), 3), lo), hi);  // scroll up = up / front / right
  goSoon(mm);
};
// the colour bar next to each brain scrolls the slices too (not the page)
[["glL", L], ["glR", R], ["glF", F]].forEach(([id, nv]) => { if (!nv) return;
  document.getElementById(id).closest(".body").addEventListener("wheel", (e) => {
    if (!wheelHandler || (nv === F && fdaMode === "3d")) return;
    wheelHandler(nv, e); }, { passive: false }); });
const jumps = document.getElementById("jumps");
if (!D.jumps.length) jumps.remove();
for (const j of D.jumps) { const b = document.createElement("button"); b.className = `btn ${j.cls}`; b.textContent = j.label;
  b.onclick = () => { clicked = true; goTo(j.mm); }; jumps.appendChild(b); }

let mapOn = document.querySelector("#maps .on")?.dataset.map ?? "off";
const shown = (t) => { if (t !== "whole") return t === mapOn;
  const c = document.querySelector(`[data-toggle="${t}"]`); return !c || c.checked; };
const mapButtons = document.querySelectorAll("[data-map]");
mapButtons.forEach(b => b.onclick = () => { mapOn = b.dataset.map;
  mapButtons.forEach(x => x.classList.toggle("on", x === b)); applyLayers(); update(); });
const applyLayers = () => {  // a layer shows if its checkbox is ticked; a hidden map's colour bar is hidden too
  for (const [nv, layers] of [[L, D.L], [R, D.R]])
    layers.forEach((l, i) => { if (l.toggle) nv.setOpacity(i, shown(l.toggle) ? l.opacity : 0); });
  document.querySelectorAll(".occ").forEach(d => d.style.visibility = shown(d.dataset.for) ? "" : "hidden");
  document.querySelectorAll(".legend .occ").forEach(d => d.style.display = shown(d.dataset.for) ? "" : "none");
};
document.querySelectorAll("[data-toggle]").forEach(c => c.onchange = applyLayers);
applyLayers();
applyGuide();
goTo(mmOf(L));
setupSlider();

const infoAll = document.getElementById("infoall");
if (infoAll) infoAll.onclick = () => { const cards = [...document.querySelectorAll("details.ic")], open = !cards.every(c => c.open);
  cards.forEach(c => c.open = open); infoAll.textContent = open ? "Close all" : "Open all"; };
document.querySelectorAll("details.ic").forEach(c => c.ontoggle = () => { if (infoAll)
  infoAll.textContent = [...document.querySelectorAll("details.ic")].every(x => x.open) ? "Close all" : "Open all"; });
// #anon (for screenshots to share): no scan ID in the title or the tab
if (location.hash.includes("anon")) { document.querySelector("header h1").textContent = "Example scan"; document.title = "Case viewer"; }

// for testing: open at a given spot / view from the address, e.g. viewer.html#z10, #coronal, #fda3d
const zh = location.hash.match(/z(-?\d+)/);
if (zh) { clicked = true; goTo([-50, -55, +zh[1]]); }
if (location.hash.includes("coronal")) document.querySelector('[data-view="1"]').click();
if (location.hash.includes("sagittal")) document.querySelector('[data-view="2"]').click();
if (location.hash.includes("all3")) document.querySelector('[data-view="3"]').click();
if (location.hash.includes("fda3d") && F) document.querySelector('[data-guide="fda3d"]').click();
else if (location.hash.includes("fda") && F) document.querySelector('[data-guide="fda"]').click();
if (location.hash.includes("ctr") && F) document.querySelector('[data-guide="ctr"]')?.click();
</script></body></html>
"""

if __name__ == "__main__":
    main()

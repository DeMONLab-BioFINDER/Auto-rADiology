"""Small synthetic dataset in the same layout as the real one, for the tests.

<root>/data/demo.csv                 development set (training pool + held-out test), IDs 0..n_dev-1
<root>/data/demo_AVID_unseen.csv     external set, IDs n_dev..n_dev+n_ext-1
<root>/data/<data_type>/tau_batch_*.pt + tau_pt_manifest.json   cached image tensors, as made by
                                     scripts/convert_tau_pkl_to_pt.py (the fast path used on Berzelius)

<root>/data/pkl/tau_batch_*.pkl      the same images as "original" scans (list of {"image", "meta": {"affine"}}),
                                     read by the SUVR analyses (asymmetry, voxelwise)
<root>/data/masks/                   reference region, whole cerebellum, CenTauR masks and the FDA-region map,
                                     on the same 2 mm grid
<root>/data/atlases/lotter2025_mni_freesurfer/   a stand-in for the Desikan-Killiany atlas (same file names, a few cortex labels)

The 2 mm grid is a 16-voxel cube in MNI space whose voxels fall exactly on voxels of the real MNI grid
(91 x 109 x 91), so maps can be pasted into that grid (on_mni_grid) for the scripts that only accept it.

Read-positive scans get a bright blob in one temporal-like corner, so a model can learn something.
Everything comes from one seeded generator: the same call always writes the same files.
"""
import json
import pickle
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

VOXEL_MM = 2.0

COLUMNS = ["ID", "sID", "site", "visual_read", "CL", "age", "gender", "dx", "apoe", "amyloid_status",
           "CDR", "CDR_SB", "Universal", "MesialTemporal", "MetaTemporal", "TemporoParietal", "Frontal"]
SITES = ["ADNI", "NACC", "A4", "OASIS"]   # NACC = single reader, as in the real vote files; OASIS = left out
DATA_TYPE = "tau_fake"
ATLAS_NAME = "lotter2025_mni_freesurfer"   # the real folder name: the scripts' defaults find it
MNI_2MM = np.array([[2.0, 0, 0, -90], [0, 2.0, 0, -126], [0, 0, 2.0, -72], [0, 0, 0, 1]])   # as make_case_viewer.py
MNI_SHAPE = (91, 109, 91)


def _table(rng, ids, sites):
    n = len(ids)
    read = np.tile([0, 0, 1], n // 3 + 1)[:n]          # one in three read-positive, like the real data
    rng.shuffle(read)
    # what the image shows: mostly the read, but some read-positive scans have only borderline tau and one
    # read-negative scan has tau, so a model disagrees with the read on a few scans (as in the real data)
    tau = read.copy()
    tau[rng.choice(np.flatnonzero(read == 1), max(2, n // 10), replace=False)] = 0
    tau[rng.choice(np.flatnonzero(read == 0), 1, replace=False)] = 1
    amyloid = np.where(read == 1, 1, rng.integers(0, 2, n))
    meta = np.where(tau == 1, rng.normal(1.6, 0.2, n), np.where(read == 1, rng.normal(1.3, 0.04, n), rng.normal(1.15, 0.08, n)))
    dx = np.where(read == 1, rng.choice(["MCI", "AD", "CU"], n), rng.choice(["CU", "CU", "MCI"], n))
    cdr = np.where(dx == "CU", 0.0, np.where(dx == "MCI", 0.5, 1.0))
    return pd.DataFrame({
        "ID": ids,
        "sID": ids,
        "site": sites,
        "visual_read": read,
        "CL": np.round(np.where(amyloid == 1, rng.normal(70, 25, n), rng.normal(5, 8, n)), 1),
        "age": np.round(rng.normal(72, 7, n), 1),
        "gender": rng.integers(1, 3, n),
        "dx": dx,
        "apoe": rng.integers(0, 2, n),
        "amyloid_status": amyloid,
        "CDR": cdr,
        "CDR_SB": np.round(cdr * rng.uniform(1, 4, n), 1),
        "Universal": np.round(meta * 0.95, 3),
        "MesialTemporal": np.round(meta * 0.9 + 0.1, 3),
        "MetaTemporal": np.round(meta, 3),
        "TemporoParietal": np.round(meta * 0.97, 3),
        "Frontal": np.round(1.0 + (meta - 1.0) * 0.4, 3),
    })[COLUMNS], tau


def _votes(rng, table, tau):
    """Per-reader votes (0 = negative, 1 = moderate, 2 = frequent): one reader for NACC, three otherwise,
    with some 2-1 splits; the majority always matches visual_read, as in the real files."""
    rows = []
    for (_, r), t in zip(table.iterrows(), tau):
        grade = 0 if r.visual_read == 0 else (1 if t == 0 else int(rng.integers(1, 3)))
        if r.site == "NACC":
            reads = [grade, np.nan, np.nan]
        else:
            reads = [grade, grade, grade]
            if rng.random() < 0.3:                       # one reader disagrees
                reads[int(rng.integers(0, 3))] = 1 if grade == 0 else 0
        rows.append({"ID": r.ID, "cohort": r.site, "visual_read_binary": int(r.visual_read),
                     "visual_read_3_cat": grade, "read_1": reads[0], "read_2": reads[1], "read_3": reads[2]})
    return pd.DataFrame(rows)


def _volumes(rng, has_tau, size):
    g = np.linspace(-1, 1, size)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")   # axis 0 = x (left-right), as in NIfTI and the real tensors
    head = np.exp(-(xx**2 + yy**2 + zz**2) / 0.5)                    # smooth "head"
    right = np.exp(-((xx - 0.4)**2 + (yy + 0.3)**2 + zz**2) / 0.05)  # "temporal" hot spot, each side
    left = np.exp(-((xx + 0.4)**2 + (yy + 0.3)**2 + zz**2) / 0.05)
    vols = []
    for r in has_tau:
        side = rng.integers(0, 3)                     # tau on the right, left or both sides
        tau = (0.5 * right if side != 1 else 0) + (0.5 * left if side != 0 else 0) if r else 0
        v = 0.4 * head + tau + rng.normal(0, 0.03, head.shape)
        vols.append(np.clip(v, 0, 1))
    return torch.tensor(np.stack(vols), dtype=torch.float32)


def make_fake_project(root, n_dev=80, n_ext=12, size=16, batch_size=8, seed=0):
    """Write the fake data under <root>/data and return that folder."""
    rng = np.random.default_rng(seed)
    data = Path(root) / "data"
    (data / DATA_TYPE).mkdir(parents=True, exist_ok=True)

    dev, dev_tau = _table(rng, np.arange(n_dev), np.resize(SITES, n_dev))
    ext, ext_tau = _table(rng, np.arange(n_dev, n_dev + n_ext), np.full(n_ext, "AVID"))
    dev.to_csv(data / "demo.csv")                 # with the unnamed index column, like the real file
    ext.to_csv(data / "demo_AVID_unseen.csv")     # run_val.py reads it with index_col=0
    _votes(rng, dev, dev_tau).to_csv(data / "IDs_reads.csv", index=False)
    _votes(rng, ext, ext_tau).to_csv(data / "AVIDIDs_reads.csv", index=False)

    vols = _volumes(rng, np.concatenate([dev_tau, ext_tau]), size)
    n_batches = int(np.ceil(len(vols) / batch_size))
    for b in range(n_batches):
        torch.save(vols[b * batch_size:(b + 1) * batch_size].clone(), data / DATA_TYPE / f"tau_batch_{b:03d}.pt")
    (data / DATA_TYPE / "tau_pt_manifest.json").write_text(json.dumps({
        "format": "tau_pt_batches_v1", "preprocessed": True, "batch_size": batch_size,
        "total_images": len(vols), "image_shape": [size] * 3, "dtype": "float32", "value_range": [0.0, 1.0],
        "file_pattern": "tau_batch_{batch_id:03d}.pt", "recipe": {"made_by": "tests/fake_data.py"},
    }, indent=2))

    # "original" scans for the SUVR analyses: same images, on a 2 mm grid centred on the origin
    affine = np.diag([VOXEL_MM, VOXEL_MM, VOXEL_MM, 1.0])
    affine[:3, 3] = -VOXEL_MM * size / 2   # -16 mm: on the MNI grid (on_mni_grid)
    (data / "pkl").mkdir(exist_ok=True)
    for b in range(n_batches):
        batch = [{"image": v.numpy()[None], "meta": {"affine": affine}} for v in vols[b * batch_size:(b + 1) * batch_size]]
        with open(data / "pkl" / f"tau_batch_{b:03d}.pkl", "wb") as f:
            pickle.dump(batch, f)
    _masks(data / "masks", size, affine)
    _atlas(data / "atlases" / ATLAS_NAME, data / "masks", size, affine)
    return data


def _masks(folder, size, affine):
    """Reference region (bottom of the head) and CenTauR-style masks (both hemispheres, around the blob)."""
    folder.mkdir(exist_ok=True)
    g = np.linspace(-1, 1, size)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    masks = {
        "voi_CerebGry_tau_2mm.nii": (zz < -0.4) & (np.abs(xx) < 0.5) & (np.abs(yy) < 0.5),
        "Meta_CenTauR.nii.gz": (np.abs(xx) > 0.2) & (np.abs(xx) < 0.7) & (np.abs(yy + 0.3) < 0.3) & (np.abs(zz) < 0.3),
        "TP_CenTauR.nii.gz": (np.abs(xx) > 0.2) & (np.abs(xx) < 0.8) & (np.abs(yy) < 0.5) & (np.abs(zz) < 0.5),
        "CenTauR.nii.gz": (np.abs(xx) > 0.1) & (np.abs(xx) < 0.8) & (np.abs(yy) < 0.7) & (np.abs(zz) < 0.6),
        "Mesial_CenTauR.nii.gz": (np.abs(xx) > 0.1) & (np.abs(xx) < 0.3) & (np.abs(yy + 0.2) < 0.2) & (zz < 0),
        "Frontal_CenTauR.nii.gz": (np.abs(xx) < 0.6) & (yy > 0.4) & (np.abs(zz) < 0.5),
    }
    for name, m in masks.items():
        nib.save(nib.Nifti1Image(m.astype(np.uint8), affine), folder / name)


def _cortex(size):
    """(x, y, z, shell): coordinates in -1..1 and a cortex-like shell inside the "head"."""
    g = np.linspace(-1, 1, size)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(xx**2 + yy**2 + zz**2)
    return xx, yy, zz, (r > 0.35) & (r < 0.85)


# DK-style labels: FreeSurfer numbers (left 1000 + k, right 2000 + k) and the FDA group each counts towards
DK = [(9, "inferiortemporal", 1), (11, "lateraloccipital", 2), (29, "superiorparietal", 3),
      (28, "superiorfrontal", 4), (33, "temporalpole", 5), (6, "entorhinal", 6)]


def _atlas(atlas_dir, masks, size, affine):
    """Fake DK atlas (file names as plot_fda_regions.py downloads them), the FDA-region map made from it
    (values 1-6 in plot_fda_regions.GROUPS order) and a whole-cerebellum mask."""
    atlas_dir.mkdir(parents=True, exist_ok=True)
    xx, yy, zz, shell = _cortex(size)
    part = np.select([yy > 0.4, (np.abs(xx) < 0.35) & (zz < 0), yy < -0.5, zz > 0.3, yy > 0.1],
                     [3, 5, 1, 2, 4], default=0)        # index into DK: frontal, entorhinal, occipital, ...
    labels = np.zeros(xx.shape, np.int16)
    fda = np.zeros(xx.shape, np.uint8)
    for k, (num, _, group) in enumerate(DK):
        here = shell & (part == k)
        labels[here & (xx < 0)] = 1000 + num
        labels[here & (xx >= 0)] = 2000 + num
        fda[here] = group
    labels[(~shell) & (np.sqrt(xx**2 + yy**2 + zz**2) <= 0.35)] = 10   # a non-cortex label (Left-Thalamus)
    nib.save(nib.Nifti1Image(labels, affine), atlas_dir / "seg-aparc.aseg_space-MNI152NLin2009cAsym_desc-smoothed.nii.gz")
    names = [(10, "Left-Thalamus")] + [(h + num, f"ctx-{side}-{name}") for side, h in (("lh", 1000), ("rh", 2000))
                                       for num, name, _ in DK]
    pd.DataFrame(names).to_csv(atlas_dir / "seg-aparc.aseg_space-MNI152NLin2009cAsym.tsv", sep="\t", header=False,
                               index=False)
    nib.save(nib.Nifti1Image(fda, affine), masks / "fda_regions_MNI152NLin2009cAsym.nii.gz")
    nib.save(nib.Nifti1Image(((zz < -0.3) & (np.abs(xx) < 0.6) & (np.abs(yy) < 0.6)).astype(np.uint8), affine),
             masks / "voi_WhlCbl_2mm.nii")


def _paste(x):
    """A fake-grid volume inside a zero volume on the real MNI 2 mm grid."""
    big = np.zeros(MNI_SHAPE, np.float32)
    start = np.round(np.linalg.solve(MNI_2MM, [-VOXEL_MM * x.shape[-1] / 2] * 3 + [1])[:3]).astype(int)
    big[tuple(slice(a, a + n) for a, n in zip(start, x.shape[-3:]))] = np.squeeze(x)
    return big


def pkl_to_mni_grid(src, dst, ids):
    """The original-scan pkls that hold these IDs (and batch 0, which sets the batch length), on the MNI grid."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("tau_batch_*.pkl"))
    with open(files[0], "rb") as f:
        n = len(pickle.load(f))
    for b in sorted({0} | {int(i) // n for i in ids}):
        with open(src / f"tau_batch_{b:03d}.pkl", "rb") as f:
            batch = pickle.load(f)
        with open(dst / f"tau_batch_{b:03d}.pkl", "wb") as f:
            pickle.dump([{"image": _paste(s["image"])[None], "meta": {"affine": MNI_2MM}} for s in batch], f)
    return dst


def to_mni_grid(src, dst):
    """Copy an occlusion folder with every NIfTI pasted into the real MNI 2 mm grid (zeros around the cube),
    for occlusion_group_maps.py and make_case_viewer.py, which only accept that grid."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.name.endswith(".nii.gz"):
            nib.save(nib.Nifti1Image(_paste(np.asarray(nib.load(f).dataobj, dtype=np.float32)), MNI_2MM), dst / f.name)
        elif f.is_file():
            dst.joinpath(f.name).write_bytes(f.read_bytes())
    return dst

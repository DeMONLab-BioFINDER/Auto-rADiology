#!/usr/bin/env python3
"""Sort <proj>/results into folders and give the old long run names short ones (22 Dec 2026).

New layout:
    results/
      visual_read/
        thesis_models/                 frozen MNI attention model + template attention model, each with its CV
        snakemake/                     where Snakemake writes (noOASIS runs) + workflow_logs/
        experiments/<data_type>/       all other visual-read runs, e.g. tau_raw_2mm_pts/final-28-seed7_20261103_151347
      suvr/
        thesis_models/                 the SUVR model (mse-cv5, mse-final-47)
        experiments/                   other SUVR-model runs
      checks/                          dataset and image checks (head_mask_check, image_geometry, voxelwise, ...)
      comparisons/                     comparisons between runs (cv_oof_comparison, seed_strategy, thresholds, ...)
      fda_regions/                     stays (Snakemake and the viewers read it from here)

Short names: the old names repeat the same middle part (..._Gothenburg_CNN3D_visual_read_2split80-20_stratify-site,
visual_read_visual-read-...). The new name keeps the experiment tag and the full date-time; the input type is the
folder the run sits in. Every run's full settings are in its RUN_INFO.txt, and results/RUN_NAMES.csv lists
old name -> new place for every folder this script moved (to trace names in old notes and slides).

Safe by default: without --apply it only prints what it would move. It never overwrites (a target that already
exists is skipped and listed) and leaves anything it doesn't recognise where it is (listed at the end).
Run it when no job is writing to results/.

Usage (from the Auto-rADiology root):
    python scripts/reorganize_results.py            # dry run
    python scripts/reorganize_results.py --apply    # move
"""
import argparse
import csv
import re
import shutil
from datetime import datetime
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]

# Folders that already are the new layout, or stay where they are.
KEEP = {"visual_read", "suvr", "checks", "comparisons", "fda_regions", "RUN_NAMES.csv"}

CHECKS = {"head_mask_check", "image_geometry", "image_sharpness", "intensity_units", "t1_rotation", "scan_inspection",
          "template_alignment", "template_alignment_pilot", "suvr_cutoffs", "visual_read_distributions", "voxelwise",
          "dataset_description", "excluded_regions"}
COMPARISONS = {"borderline_validation", "cv_calibration", "cv_oof_comparison", "discordant_comparison",
               "model_auc_comparison", "seed_strategy", "thresholds"}

# Runs made by Snakemake keep their names (Snakemake finds them by name): only their folder changes.
SNAKEMAKE = {
    "tau_T1MNI_pts-attention-noOASIS-cv5": "visual_read/snakemake",
    "tau_T1MNI_pts-attention-noOASIS-final": "visual_read/snakemake",
    "workflow_logs": "visual_read/snakemake",
    "tau_template_pts-attention-main-cv5": "visual_read/thesis_models",
    "tau_template_pts-attention-main-final": "visual_read/thesis_models",
    "tau_template_pts-avg-main-cv5": "visual_read/experiments/tau_template_pts",
    "tau_template_pts-avg-main-final": "visual_read/experiments/tau_template_pts",
}

# The frozen MNI attention model (final, 17 epochs) and the CV it took its epoch count from.
THESIS_VISUAL_READ = {
    ("tau_T1MNI_pts", "final-17-attention", "20261104_160037"),
    ("tau_T1MNI_pts", "cv5-fixedlr-attention", "20261104_124330"),
}

# SUVR-model runs, by the date-time at the end of the old name (their old names follow no single pattern).
SUVR = {
    "20260512_182116": "suvr/thesis_models/mse-cv5_20260512_182116",
    "20260512_222544": "suvr/thesis_models/mse-final-47_20260512_222544",
    "20260409_160005": "suvr/experiments/raw-metatemporal-test_20260409_160005",
    "20260425_004615": "suvr/experiments/raw-multioutput-test-4x_20260425_004615",
    "20260429_034428": "suvr/experiments/raw-multioutput-test-final_20260429_034428",
    "20260430_011604": "suvr/experiments/hypertune-final-AVID_unseen_20260430_011604",
    "20260430_011704": "suvr/experiments/hypertune-4x-AVID_unseen_20260430_011704",
    "20260511_011818": "suvr/experiments/huber02-80-20_20260511_011818",
    "20260511_023741": "suvr/experiments/huber_beta10-02-80-20_20260511_023741",
    "20260512_013546": "suvr/experiments/mse-final-3split_20260512_013546",
    "20260513_110818": "suvr/experiments/hypertune-final-AVID_unseen_20260513_110818",
    "20260521_140338": "suvr/experiments/hypertune-AVID_unseen_20260521_140338",
}
SUVR_TARGET = "MetaTemporal"   # every SUVR-model run name contains it

VISUAL_READ = re.compile(r"^(?P<dt>tau_\w+?)_Gothenburg_CNN3D_visual_read_[^_]+_stratify-site,visual_read_"
                         r"(?P<tag>.+)_(?P<ts>\d{8}_\d{6})$")
TIMESTAMP = re.compile(r"_(\d{8}_\d{6})$")


def short_tag(tag: str) -> str:
    """visual-read-final-28-seed7 -> final-28-seed7; visual_read_raw -> raw."""
    for prefix in ("visual-read-", "visual_read_"):
        if tag.startswith(prefix):
            return tag[len(prefix):]
    return tag


def new_place(name: str) -> str | None:
    """Where a top-level entry of results/ goes, relative to results/ (None = leave it)."""
    if name in KEEP:
        return None
    if name in SNAKEMAKE:
        return f"{SNAKEMAKE[name]}/{name}"
    if name in CHECKS or name.startswith("dataset_description"):
        return f"checks/{name}"
    if name in COMPARISONS:
        return f"comparisons/{name}"
    m = VISUAL_READ.match(name)
    if m and SUVR_TARGET not in name:
        dt, tag, ts = m["dt"], short_tag(m["tag"]), m["ts"]
        if (dt, tag, ts) in THESIS_VISUAL_READ:
            return f"visual_read/thesis_models/{dt}-{tag}_{ts}"
        return f"visual_read/experiments/{dt}/{tag}_{ts}"
    if SUVR_TARGET in name:
        t = TIMESTAMP.search(name)
        return SUVR.get(t[1]) if t else None
    return None


def plan(results: Path) -> tuple[list[tuple[Path, Path]], list[Path], list[tuple[Path, Path]]]:
    moves, unknown, blocked, taken = [], [], [], set()
    for entry in sorted(results.iterdir()):
        target = new_place(entry.name)
        if target is None:
            if entry.name not in KEEP:
                unknown.append(entry)
            continue
        dst = results / target
        if dst.exists() or dst in taken:
            blocked.append((entry, dst))
            continue
        taken.add(dst)
        moves.append((entry, dst))
    return moves, unknown, blocked


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(PROJ / "results"), help="The results folder (default <proj>/results).")
    p.add_argument("--apply", action="store_true", help="Move (without it: only print what would move).")
    args = p.parse_args()
    results = Path(args.results).resolve()

    moves, unknown, blocked = plan(results)
    print(f"{results}: {len(moves)} to move{'' if args.apply else ' (dry run: nothing moved)'}")
    for src, dst in moves:
        print(f"  {src.name}\n      -> {dst.relative_to(results)}")
    for src, dst in blocked:
        print(f"  NOT moved, target exists: {src.name} -> {dst.relative_to(results)}")
    for e in unknown:
        print(f"  left in place (unknown): {e.name}")
    if not args.apply:
        return

    log = results / "RUN_NAMES.csv"
    new_log = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["old_name", "new_place", "moved_on"])
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            w.writerow([src.name, dst.relative_to(results).as_posix(), datetime.now().strftime("%Y-%m-%d")])
    print(f"Moved {len(moves)}; old -> new names in {log}")


if __name__ == "__main__":
    main()

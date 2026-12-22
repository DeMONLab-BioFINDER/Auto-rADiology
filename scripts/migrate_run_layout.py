#!/usr/bin/env python3
"""Move the analysis outputs of runs made before 16 Dec 2026 into the current layout: <run>/analysis/<set>/<topic>/.

Old layout -> new layout (set = test, or the external set: avid, oasis, ...; topic = the analysis/ folder of the
script that made the file):
    <run>/figures/<file>                          -> analysis/test/<topic>/<file>
    <run>/figures/<name>_<set>/ (or <name>/)      -> analysis/<set>/<topic>/<name>/   e.g. asymmetry_avid -> avid/discordant/asymmetry
    <run>/figures/ohbm/                           -> analysis/<set>/ohbm2027/ (by file name: figure1_oasis.png -> oasis)
    <run>/validation/figures_<set>/ (older: validation/figures/ = AVID)  -> analysis/<set>/<topic>/
    <run>/validation/visualization/occlusion_all_..._ov0.5/group_maps/   -> analysis/<set>/occlusion/
    <run>/validation/visualization/viewers_<name>_<set>/                -> analysis/<set>/viewers/<name>/
    <run>/validation/visualization/{case,split}_review.html              -> analysis/  (links to the viewers rewritten)
    <proj>/results/reader_votes/<run>_<dataset>/                         -> analysis/<set>/discordant/reader_votes/
What stays: RUN_INFO.txt, splits/, final_model/, the predictions (evaluation/, validation/*.csv) and the per-scan
occlusion maps (validation/visualization/occlusion_all_*/). <proj>/results/dataset_description* and
excluded_regions/ are left alone: they were shared by all models, so they can't be assigned to one run (rerun the
analysis driver to remake them inside each run). SUVR-model runs and CV runs keep their figures/ folders as they are.

Folders the script doesn't know (outputs of scripts now in archive/, e.g. focal_tau_test) go to
analysis/<set>/other/; old backup copies (validation/figures_previous_<n>/) and the older (by file date) of two copies of
the same file (validation/figures/ vs validation/figures_avid/) go to analysis/old/, so nothing is lost or overwritten.

One known gap: in the old layout the follow-up's test-and-external versions of figures/performance_summary/,
figures/regressions/ and figures/regional_suvr_by_group_sets.png sat in the test folder, overwritten by whichever
external set ran last. They stay in analysis/test/ (the plot goes to the external set's folder if the run has only one).
Rerunning run_discordant-followup.sh puts fresh copies in each external set's folder.

Safe by default: without --apply it only prints what it would move. It never overwrites (a file that already exists
at the new place is skipped and listed), and files it can't place are left where they are and listed.
With --apply, every move is written to <run>/analysis/MIGRATION_LOG.txt.

Usage (from the Auto-rADiology root; run folders as names in <proj>/results or full paths):
    python scripts/migrate_run_layout.py <run> [<run> ...]            # dry run: what would move
    python scripts/migrate_run_layout.py <run> [<run> ...] --apply    # move
"""
import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

from analysis.common.paths import PROJ, set_folder

# loose files (old figures/ and validation/figures_<set>/) -> topic, by name; first match wins
TOPIC_RULES = [
    (r"visual_read_discordant_by_", "performance"),
    (r"visual_read_(performance_stats|roc|pr_curve|probability_by_class|classification_breakdown|agreement_|subgroup_"
     r"|model_vs_|class_balance)", "performance"),
    (r"visual_read_(calibration|confidence_|confidently_wrong|probability_vs_suvr|suvr_cutoffs)", "confidence"),
    (r"visual_read_(discordant_|errors_|kappa_|regions_model_pos_vs_neg)|read_positive_|regional_suvr_by_group"
     r"|discordant_summary_table", "discordant"),
]
# subfolders of the old figures folders -> (topic, new name); the old name may end in _<set>
SUBDIRS = {
    "performance_summary": ("performance", "performance_summary"),
    "performance_without_adrc": ("performance", "performance_without_adrc"),
    "regressions": ("performance", "regressions"),
    "asymmetry": ("discordant", "asymmetry"),
    "asymmetry_allregions": ("discordant", "asymmetry_allregions"),
    "discordant_by_confidence": ("discordant", "discordant_by_confidence"),
    "amyloid_negative_read_positive": ("discordant", "amyloid_negative_read_positive"),
    "dataset_description": ("dataset", "dataset_description"),
    "excluded_regions": ("dataset", "excluded_regions"),
    "voxelwise_stats": ("voxelwise", "voxelwise_stats"),
    "voxelwise_discordant": ("voxelwise", "voxelwise_discordant"),
    "voxelwise_discordant_wholebrain": ("voxelwise", "voxelwise_discordant_wholebrain"),
}
# SUVR-model and CV-summary figures keep the old figures/ layout (not part of this change): not moved, not reported
KEEP = re.compile(r"suvr_|cv_summary_stats|visual_read_cv_fold_metrics")
# single-set external runs: the follow-up's combined plot (old figures/) belongs to that set
SETS_PLOT = "regional_suvr_by_group_sets.png"
OCC = re.compile(r"occlusion_all_(?:(.+?_unseen)_)?logit_median_brain_mask4_ov0\.5$")


def topic_of(name: str) -> str | None:
    return next((t for pattern, t in TOPIC_RULES if re.match(pattern, name)), None)


def external_sets(run: Path) -> list[str]:
    """The run's external sets as folder names (avid, oasis, ...), from its zero-shot result files."""
    names = {m.group(1) for f in (run / "validation").glob("External_validation_*__*_zeroshot_results.csv")
             if (m := re.match(r"External_validation_(.+?)__", f.name))}
    return sorted(set_folder(n) for n in names)


def split_set_suffix(name: str, sets: list[str]) -> tuple[str, str]:
    """'asymmetry_avid' -> ('asymmetry', 'avid'); 'regressions' -> ('regressions', 'test')."""
    for s in ["test", *sets]:
        if name.endswith(f"_{s}"):
            return name[: -len(s) - 1], s
    return name, "test"


def ohbm_set(name: str, sets: list[str]) -> str:
    if name.startswith("figure_occlusion"):          # test next to the left-out cohort: with that cohort
        others = [s for s in sets if s != "avid"]
        return others[0] if others else (sets[0] if sets else "test")
    for s in sets:
        if re.search(rf"_(with_)?{s}(?=[_.])", name):
            return s
    return "test"


def plan(run: Path, votes_root: Path) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """(moves, files left in place) for one run. Moves are whole folders where a folder maps as a whole."""
    sets = external_sets(run)
    moves, left = [], []
    new = run / "analysis"

    def figures_folder(folder: Path, set_name: str):
        for p in sorted(folder.iterdir()):
            if p.is_file() and KEEP.match(p.name):
                continue
            if p.is_file():
                topic = topic_of(p.name)
                s = sets[0] if p.name == SETS_PLOT and set_name == "test" and len(sets) == 1 else set_name
                (moves.append((p, new / s / topic / p.name)) if topic else left.append(p))
            elif p.name == "ohbm":
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        moves.append((f, new / ohbm_set(f.name, sets) / "ohbm2027" / f.relative_to(p)))
            else:
                base, s = split_set_suffix(p.name, sets)
                s = set_name if set_name != "test" else s
                # longest known name the folder starts with, e.g. dataset_description_check -> dataset_description
                key = max((k for k in SUBDIRS if base == k or base.startswith(k + "_")), key=len, default=None)
                if key:
                    topic, sub = SUBDIRS[key]
                    moves.append((p, new / s / topic / (sub + base[len(key):])))
                elif base.endswith("_viewers"):              # e.g. model_pos_read_neg_viewers
                    moves.append((p, new / s / "viewers" / base.removesuffix("_viewers")))
                else:                                        # outputs of scripts now in archive/ (focal_tau, ...)
                    moves.append((p, new / s / "other" / base))

    if (run / "figures").is_dir():
        figures_folder(run / "figures", "test")
    for folder in sorted((run / "validation").glob("figures*"), key=lambda f: (f.name == "figures", f.name)):
        if not folder.is_dir():
            continue
        s = folder.name.removeprefix("figures_") if folder.name != "figures" else "avid"
        if s in sets or s == "avid":
            figures_folder(folder, s)
        else:                                                # e.g. figures_previous_<n>: an old backup copy
            moves.append((folder, new / "old" / folder.name))
    vis = run / "validation" / "visualization"
    if vis.is_dir():
        for p in sorted(vis.iterdir()):
            m = OCC.match(p.name)
            if m and (p / "group_maps").is_dir():
                moves.append((p / "group_maps", new / set_folder(m.group(1)) / "occlusion"))
            elif p.is_dir() and (mv := re.match(r"viewers_(.+)_([^_]+)$", p.name)) and mv.group(2) in ("test", *sets):
                moves.append((p, new / mv.group(2) / "viewers" / mv.group(1)))   # e.g. viewers_confident_avid
            elif p.name in ("case_review.html", "split_review.html"):
                moves.append((p, new / p.name))
    for d in sorted(votes_root.glob(f"{run.name}_*")) if votes_root.is_dir() else []:
        rest = d.name[len(run.name) + 1:]
        s = "oof" if rest.startswith("oof_") else set_folder(rest)
        moves.append((d, new / s / "discordant" / "reader_votes"))
    # a destination used twice (e.g. validation/figures and validation/figures_avid both hold AVID files):
    # the newer file gets the place, the older one is kept under analysis/old/<its old path>
    def old_place(s):
        return new / "old" / (s.relative_to(run) if s.is_relative_to(run) else s.name)
    winner = {}
    for s, d in moves:
        if d not in winner or s.stat().st_mtime > winner[d].stat().st_mtime:
            winner[d] = s
    return [(s, d if winner[d] == s else old_place(s)) for s, d in moves], left


def rewrite_review_links(page: Path, moves: list[tuple[Path, Path]]) -> int:
    """The review pages link to each viewer by its full file:// path: point them to the moved viewers."""
    text = page.read_text()
    n = 0
    for src, dst in moves:
        if "viewers" in dst.parts:
            # the page may hold the path as written or with links resolved (e.g. /proj on Berzelius)
            for old in {src.absolute().as_uri() + "/", src.resolve().as_uri() + "/"}:
                n += text.count(old)
                text = text.replace(old, dst.absolute().as_uri() + "/")
    page.write_text(text)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--apply", action="store_true", help="Move the files (default: only print what would move).")
    p.add_argument("--reader_votes_dir", default=str(PROJ / "results" / "reader_votes"))
    args = p.parse_args()
    votes_root = Path(args.reader_votes_dir)

    for r in args.runs:
        run = Path(r) if (Path(r).is_absolute() or Path(r).exists()) else PROJ / "results" / r
        if not run.is_dir():
            print(f"\n{run}: no such folder, skipped")
            continue
        moves, left = plan(run, votes_root)
        print(f"\n=== {run.name}: {len(moves)} moves, {len(left)} files left in place"
              + ("" if args.apply else " (dry run: nothing moved)"))
        clashes = [(s, d) for s, d in moves if d.exists()]
        for s, d in moves:
            flag = "  EXISTS, skipped" if (s, d) in clashes else ""
            print(f"  {s.relative_to(run) if s.is_relative_to(run) else s}  ->  {d.relative_to(run)}{flag}")
        for f in left:
            print(f"  left in place (unknown): {f.relative_to(run)}")
        if not args.apply or not moves:
            continue
        done = []
        for s, d in moves:
            if (s, d) in clashes or d.exists():
                if (s, d) not in clashes:
                    clashes.append((s, d))
                    print(f"  EXISTS, skipped: {d.relative_to(run)}")
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
            done.append((s, d))
        for page in ("case_review.html", "split_review.html"):
            if (run / "analysis" / page).exists():
                n = rewrite_review_links(run / "analysis" / page, done)
                print(f"  {page}: {n} viewer links updated")
        # empty old folders
        for old in [run / "figures", *(run / "validation").glob("figures*")]:
            for d in sorted([x for x in old.rglob("*") if x.is_dir()] + [old], key=lambda x: len(x.parts), reverse=True):
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
        log = run / "analysis" / "MIGRATION_LOG.txt"
        with log.open("a") as fh:
            fh.write(f"# {datetime.now():%Y-%m-%d %H:%M} scripts/migrate_run_layout.py\n")
            fh.writelines(f"{s} -> {d}\n" for s, d in done)
            fh.writelines(f"skipped, already exists: {s} -> {d}\n" for s, d in clashes)
            fh.writelines(f"left in place: {f}\n" for f in left)
        print(f"  moved {len(done)}; log: {log}")


if __name__ == "__main__":
    main()

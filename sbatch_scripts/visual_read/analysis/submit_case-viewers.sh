#!/bin/bash
# SLURM batch job script for Berzelius HOPPER (CPU partition, no GPU) - submit from a login node.
#
# Case viewers (analysis/viewers/make_case_viewer.py) for every discordant scan of one final MNI model, test and
# AVID, then the case review page (make_case_review.py) linking to them. Everything stays on Berzelius: open
# <run>/analysis/case_review.html in Firefox inside ThinLinc. Viewers: <run>/analysis/<set>/viewers/discordant/. Reading the original images from the
# pkls is the slow part (several minutes per set).
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh <final_run_folder>
#   ANSWERS=<earlier review csv> sbatch ...   pre-fills the review page with earlier answers (columns Set, ID + questions)
#   SPLIT=1 sbatch ...   instead: every scan where the three readers split 2-1 (any model call, both reads). Reruns
#                        analyze_reader_votes.py (fast) for its 7_split_vote_cases.csv, then <set>/viewers/split/ and
#                        <run>/analysis/split_review.html (same questions and answer saving as case_review.html).

#SBATCH -A berzelius-2026-231
#SBATCH -p berzelius-hopper-cpu
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -J case-viewers
#SBATCH -o ../logs/case-viewers-%j.out
#SBATCH -e ../logs/case-viewers-%j.err

module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate ai-pet
set -eo pipefail

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

RUN_ARG="$1"
[[ -n "$RUN_ARG" ]] || { echo "Usage: sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh <final_run_folder>"; exit 1; }
if [[ "$RUN_ARG" = /* ]]; then RUN="$RUN_ARG"; else RUN="$(cd .. && pwd)/results/$RUN_ARG"; fi
[[ -d "$RUN" ]] || { echo "No such run folder: $RUN"; exit 1; }

V="$RUN/validation/visualization"
T="$V/occlusion_all_logit_median_brain_mask4_ov0.5"
A="$V/occlusion_all_AVID_unseen_logit_median_brain_mask4_ov0.5"
OUT="$RUN/analysis"
CT="$OUT/test/discordant/discordant_by_confidence/cases.csv"
CA="$OUT/avid/discordant/discordant_by_confidence/cases.csv"
COMMON=(--pkl_dir "${PKL_DIR:-/proj/berzelius-2024-156/dataset/tau-PET/tau_T1MNI}" --cbl_mask "$DATA/masks/voi_WhlCbl_2mm.nii"
        --regions "$DATA/masks/fda_regions_MNI152NLin2009cAsym.nii.gz" --centaur_dir "$DATA/masks")
# "About this scan" section of each viewer: demographics + per-reader votes for that set
INFO_T=(--demo_csv "$DATA/demo.csv" --votes "$DATA/IDs_reads.csv")
INFO_A=(--demo_csv "$DATA/demo_AVID_unseen.csv" --votes "$DATA/AVIDIDs_reads.csv")
ids() { python -c "import pandas as pd; print(','.join(pd.read_csv('$1')['ID'].astype(str)))"; }

if [[ -n "$SPLIT" ]]; then
  echo "================ reader votes (split list) ================"
  python analysis/discordant/analyze_reader_votes.py "$RUN" --votes "$DATA/IDs_reads.csv" --dataset Gothenburg \
    --demo_csv "$DATA/demo.csv"
  python analysis/discordant/analyze_reader_votes.py "$RUN" --votes "$DATA/AVIDIDs_reads.csv" --dataset AVID_unseen \
    --demo_csv "$DATA/demo_AVID_unseen.csv"
  CT="$OUT/test/discordant/reader_votes/7_split_vote_cases.csv"
  CA="$OUT/avid/discordant/reader_votes/7_split_vote_cases.csv"
  echo "================ split viewers ================"
  [[ -n "$(ids "$CT")" ]] && python analysis/viewers/make_case_viewer.py --vis_dir "$T" --ids "$(ids "$CT")" "${COMMON[@]}" "${INFO_T[@]}" --out_dir "$OUT/test/viewers/split"
  [[ -n "$(ids "$CA")" ]] && python analysis/viewers/make_case_viewer.py --vis_dir "$A" --ids "$(ids "$CA")" "${COMMON[@]}" "${INFO_A[@]}" --out_dir "$OUT/avid/viewers/split"
  python analysis/viewers/make_case_review.py --cases "test=$CT" "AVID=$CA" \
    --viewers "test=$OUT/test/viewers/split" "AVID=$OUT/avid/viewers/split" \
    ${ANSWERS:+--answers "$ANSWERS"} --out "$OUT/split_review.html"
  exit 0
fi

echo "================ test viewers ================"
python analysis/viewers/make_case_viewer.py --vis_dir "$T" --ids "$(ids "$CT")" "${COMMON[@]}" "${INFO_T[@]}" --out_dir "$OUT/test/viewers/discordant"
echo "================ AVID viewers ================"
python analysis/viewers/make_case_viewer.py --vis_dir "$A" --ids "$(ids "$CA")" "${COMMON[@]}" "${INFO_A[@]}" --out_dir "$OUT/avid/viewers/discordant"
echo "================ review page ================"
python analysis/viewers/make_case_review.py --cases "test=$CT" "AVID=$CA" \
  --viewers "test=$OUT/test/viewers/discordant" "AVID=$OUT/avid/viewers/discordant" \
  ${ANSWERS:+--answers "$ANSWERS"} --out "$OUT/case_review.html"

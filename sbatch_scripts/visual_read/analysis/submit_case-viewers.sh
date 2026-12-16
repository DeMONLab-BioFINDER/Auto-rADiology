#!/bin/bash
# SLURM batch job script for Berzelius HOPPER (CPU partition, no GPU) - submit from a login node.
#
# Case viewers (analysis/viewers/make_case_viewer.py) for every discordant scan of one final MNI model, test and
# AVID, then the case review page (make_case_review.py) linking to them. Everything stays on Berzelius: open
# <run>/validation/visualization/case_review.html in Firefox inside ThinLinc. Reading the original images from the
# pkls is the slow part (several minutes per set).
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh <final_run_folder>
#   ANSWERS=<earlier review csv> sbatch ...   pre-fills the review page with earlier answers (columns Set, ID + questions)
#   SPLIT=1 sbatch ...   instead: every scan where the three readers split 2-1 (any model call, both reads). Reruns
#                        analyze_reader_votes.py (fast) for its 7_split_vote_cases.csv, then viewers_split_<set>/ and
#                        split_review.html (same questions and answer saving as case_review.html).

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
CT="$RUN/figures/discordant_by_confidence/cases.csv"
CA="$RUN/validation/figures_avid/discordant_by_confidence/cases.csv"   # older runs: validation/figures
[[ -f "$CA" ]] || CA="$RUN/validation/figures/discordant_by_confidence/cases.csv"
COMMON=(--pkl_dir "${PKL_DIR:-/proj/berzelius-2024-156/dataset/tau-PET/tau_T1MNI}" --cbl_mask "$DATA/masks/voi_WhlCbl_2mm.nii"
        --regions "$DATA/masks/fda_regions_MNI152NLin2009cAsym.nii.gz")
# "About this scan" section of each viewer: demographics + per-reader votes for that set
INFO_T=(--demo_csv "$DATA/demo.csv" --votes "$DATA/IDs_reads.csv")
INFO_A=(--demo_csv "$DATA/demo_AVID_unseen.csv" --votes "$DATA/AVIDIDs_reads.csv")
ids() { python -c "import pandas as pd; print(','.join(pd.read_csv('$1')['ID'].astype(str)))"; }

if [[ -n "$SPLIT" ]]; then
  VOTES_OUT="$(cd .. && pwd)/results/reader_votes"
  RUN_NAME=$(basename "$RUN")
  echo "================ reader votes (split list) ================"
  python analysis/discordant/analyze_reader_votes.py "$RUN" --votes "$DATA/IDs_reads.csv" --dataset Gothenburg \
    --demo_csv "$DATA/demo.csv" --out_dir "$VOTES_OUT"
  python analysis/discordant/analyze_reader_votes.py "$RUN" --votes "$DATA/AVIDIDs_reads.csv" --dataset AVID_unseen \
    --demo_csv "$DATA/demo_AVID_unseen.csv" --out_dir "$VOTES_OUT"
  CT="$VOTES_OUT/${RUN_NAME}_Gothenburg/7_split_vote_cases.csv"
  CA="$VOTES_OUT/${RUN_NAME}_AVID_unseen/7_split_vote_cases.csv"
  echo "================ split viewers ================"
  [[ -n "$(ids "$CT")" ]] && python analysis/viewers/make_case_viewer.py --vis_dir "$T" --ids "$(ids "$CT")" "${COMMON[@]}" "${INFO_T[@]}" --out_dir "$V/viewers_split_test"
  [[ -n "$(ids "$CA")" ]] && python analysis/viewers/make_case_viewer.py --vis_dir "$A" --ids "$(ids "$CA")" "${COMMON[@]}" "${INFO_A[@]}" --out_dir "$V/viewers_split_avid"
  python analysis/viewers/make_case_review.py --cases "test=$CT" "AVID=$CA" \
    --viewers "test=$V/viewers_split_test" "AVID=$V/viewers_split_avid" \
    ${ANSWERS:+--answers "$ANSWERS"} --out "$V/split_review.html"
  exit 0
fi

echo "================ test viewers ================"
python analysis/viewers/make_case_viewer.py --vis_dir "$T" --ids "$(ids "$CT")" "${COMMON[@]}" "${INFO_T[@]}" --out_dir "$V/viewers_discordant_test"
echo "================ AVID viewers ================"
python analysis/viewers/make_case_viewer.py --vis_dir "$A" --ids "$(ids "$CA")" "${COMMON[@]}" "${INFO_A[@]}" --out_dir "$V/viewers_discordant_avid"
echo "================ review page ================"
python analysis/viewers/make_case_review.py --cases "test=$CT" "AVID=$CA" \
  --viewers "test=$V/viewers_discordant_test" "AVID=$V/viewers_discordant_avid" \
  ${ANSWERS:+--answers "$ANSWERS"} --out "$V/case_review.html"

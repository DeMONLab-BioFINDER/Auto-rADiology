#!/bin/bash
# SLURM batch job script for Berzelius (or run with bash on a login node: CPU only, ~15-30 min).
#
# Discordant-case follow-up for one final MNI visual-read model that already went through
# run_visual-read-analysis.sh and occlusion (submit_occlusion-all.sh + merge_occlusion_chunks.py).
# Runs only the new / changed steps, on the held-out test set and AVID separately (never pooled):
#   0. replots with plain titles and read-based labels (same numbers; every test is seeded): performance summary,
#      Figure 1, plot_visual_read_results.py, subgroup tests, confidence, discordant findings, asymmetry
#      (test and the external set; also test + external regional SUVR in one figure)
#   1. reader votes (adds 6_grade_at_same_suvr.csv: reader tau score at the same meta-temporal SUVR)
#   2. occlusion group maps (CenTauR shares + the share of evidence outside the cortex)
#   3. (removed: occlusion_vs_tau.py, now in archive/results_plotting/)
#   4. discordant_summary_table.py (one table: plain + same-tau-level results, collated)
#   5. discordant_by_confidence.py (every disagreeing scan by confidence band, everything joined)
#   6. amyloid_negative_read_positive.py (case series: what amyloid-negative Read + scans have in common)
# The voxelwise maps are a separate job: submit_voxelwise-discordant.sh (see its usage for this model).
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/visual_read/analysis/run_discordant-followup.sh <final run folder>
#   bash   sbatch_scripts/visual_read/analysis/run_discordant-followup.sh <final run folder>
# Settings: DATA (default <proj>/data, with demo.csv, demo_AVID_unseen.csv, IDs_reads.csv, AVIDIDs_reads.csv, masks/),
#           EXT (default AVID_unseen).

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH -t 03:00:00
#SBATCH -J discordant-followup
#SBATCH -o ../logs/discordant-followup-%j.out
#SBATCH -e ../logs/discordant-followup-%j.err

module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate ai-pet 2>/dev/null || true
set -o pipefail

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/analysis/run_discordant-followup.sh ..."; exit 1; }
RUN_ARG="$1"
[[ -n "$RUN_ARG" ]] || { echo "Usage: sbatch sbatch_scripts/visual_read/analysis/run_discordant-followup.sh <final run folder>"; exit 1; }
if [[ "$RUN_ARG" = /* ]]; then RUN="$RUN_ARG"; else RUN="$(cd .. && pwd)/results/$RUN_ARG"; fi
[[ -d "$RUN" ]] || { echo "No such run folder: $RUN"; exit 1; }

PROJ_RESULTS="${PROJ_RESULTS:-$(cd .. && pwd)/results}"
DATA="${DATA:-$(cd .. && pwd)/data}"
EXT="${EXT:-AVID_unseen}"
ext=$(echo "${EXT%_unseen}" | tr '[:upper:]' '[:lower:]')
MASKS="$DATA/masks"
RUN_NAME=$(basename "$RUN")
VIS="$RUN/validation/visualization"
LOG="$RUN/discordant_followup_log_$(date +%Y%m%d_%H%M).txt"
FAILED=()
step() {  # step "<name>" cmd args...
  local name="$1"; shift
  echo -e "\n================ $name ================" | tee -a "$LOG"
  if "$@" 2>&1 | tee -a "$LOG"; [[ ${PIPESTATUS[0]} -eq 0 ]]; then :; else FAILED+=("$name"); fi
}
echo "Run: $RUN | test + $EXT" | tee "$LOG"

# set: label | demo csv | votes csv | predictions dataset name | confidence/figures folder | asymmetry folder | occlusion folder
# external-set figures live in validation/figures_<ext> (analysis/common/paths.py, external_figures_dir); older runs had them in
# validation/figures: rename that folder once so old and new outputs end up together
EXT_FIG="$RUN/validation/figures_$ext"
if [[ ! -d "$EXT_FIG" && -d "$RUN/validation/figures" ]]; then
  mv "$RUN/validation/figures" "$EXT_FIG" && echo "Renamed validation/figures -> figures_$ext (older run layout)" | tee -a "$LOG"
fi
SETS=(
  "test|$DATA/demo.csv|$DATA/IDs_reads.csv|Gothenburg|$RUN/figures|$RUN/figures/asymmetry_test|$VIS/occlusion_all_logit_median_brain_mask4_ov0.5"
  "$ext|$DATA/demo_${EXT}.csv|$DATA/AVIDIDs_reads.csv|$EXT|$EXT_FIG|$RUN/figures/asymmetry_$ext|$VIS/occlusion_all_${EXT}_logit_median_brain_mask4_ov0.5"
)
[[ "$EXT" == *AVID* ]] || SETS[1]="${SETS[1]/AVIDIDs_reads.csv/IDs_reads.csv}"  # a left-out cohort is in the pool file

# ---- 0. relabelled replots (same data, read-based wording)
EXT_DEMO="$DATA/demo_${EXT}.csv"
step "0 performance summary (test + $EXT)" python analysis/performance/performance_summary_visual_read.py "$RUN" \
  --sets test avid --demo_csv "$DATA/demo.csv" --ext_dataset "$EXT" --ext_demo_csv "$EXT_DEMO"
step "0 Figure 1 test" python analysis/ohbm2027/ohbm_figure1.py "$RUN" --demo_csv "$DATA/demo.csv"
step "0 regressions (test + $EXT)" python analysis/performance/regress_model_output_visual_read.py "$RUN" \
  --sets test avid --demo_csv "$DATA/demo.csv" --ext_dataset "$EXT" --ext_demo_csv "$EXT_DEMO"
step "0 Figure 1 $EXT" python analysis/ohbm2027/ohbm_figure1.py "$RUN" --sets avid --ext_dataset "$EXT" --ext_demo_csv "$EXT_DEMO"
step "0 visual-read plots test" python analysis/performance/plot_visual_read_results.py "$RUN" --dataset Gothenburg --demo_csv "$DATA/demo.csv"
T0=(--dataset Gothenburg --demo_csv "$DATA/demo.csv")
A0=(--dataset "$EXT" --demo_csv "$EXT_DEMO")
PKL_DIR="${PKL_DIR:-/proj/berzelius-2024-156/dataset/tau-PET/tau_T1MNI}"
step "0 subgroups test" python analysis/performance/analyze_subgroup_performance_visual_read.py "$RUN" "${T0[@]}"
step "0 confidence test" python analysis/confidence/analyze_model_confidence_visual_read.py "$RUN" "${T0[@]}"
step "0 discordant findings test" python analysis/discordant/plot_discordant_findings.py "$RUN" "${T0[@]}"
step "0 patient characteristics test" python analysis/discordant/read_positive_factors_at_same_suvr.py "$RUN" "${T0[@]}"
step "0 regional SUVR test" python analysis/discordant/regional_suvr_by_group.py "$RUN" "${T0[@]}"
step "0 asymmetry test" python analysis/discordant/asymmetry_visual_read.py "$RUN" --set test --pkl_dir "$PKL_DIR" \
  --ref_mask "$MASKS/voi_CerebGry_tau_2mm.nii" --centaur_dir "$MASKS" --demo_csv "$DATA/demo.csv"
step "0 asymmetry $EXT" python analysis/discordant/asymmetry_visual_read.py "$RUN" --set avid --ext_dataset "$EXT" \
  --ext_demo_csv "$EXT_DEMO" --pkl_dir "$PKL_DIR" --ref_mask "$MASKS/voi_CerebGry_tau_2mm.nii" --centaur_dir "$MASKS" \
  --out_dir "$RUN/figures/asymmetry_$ext"
# the per-dataset scripts write the external set's figures to validation/figures_<ext> themselves
step "0 visual-read plots $EXT" python analysis/performance/plot_visual_read_results.py "$RUN" "${A0[@]}"
step "0 subgroups $EXT" python analysis/performance/analyze_subgroup_performance_visual_read.py "$RUN" "${A0[@]}"
step "0 confidence $EXT" python analysis/confidence/analyze_model_confidence_visual_read.py "$RUN" "${A0[@]}"
step "0 discordant findings $EXT" python analysis/discordant/plot_discordant_findings.py "$RUN" "${A0[@]}"
step "0 patient characteristics $EXT" python analysis/discordant/read_positive_factors_at_same_suvr.py "$RUN" "${A0[@]}"
step "0 regional SUVR $EXT" python analysis/discordant/regional_suvr_by_group.py "$RUN" "${A0[@]}"
# regional SUVR, test and the external set side by side (the slide version)
step "0 regional SUVR test + $EXT (one figure)" python analysis/discordant/regional_suvr_by_group.py \
  --plot_from "Held-out test=$RUN/figures/regional_suvr_by_group_data.csv" "${EXT%_unseen}=$EXT_FIG/regional_suvr_by_group_data.csv" \
  --out "$RUN/figures/regional_suvr_by_group_sets.png" --title "" --no_dots --no_note --ymax 2.6

for S in "${SETS[@]}"; do
  IFS="|" read -r label demo votes dataset fig asym occ <<< "$S"
  name="Held-out test"; [[ "$label" != test ]] && name="$EXT"
  votes_out="$PROJ_RESULTS/reader_votes/${RUN_NAME}_${dataset}"

  [[ -f "$votes" ]] && step "1 reader votes $label" python analysis/discordant/analyze_reader_votes.py "$RUN" \
    --votes "$votes" --dataset "$dataset" --demo_csv "$demo" --out_dir "$PROJ_RESULTS/reader_votes"
  if [[ -f "$occ/summary.csv" ]]; then
    step "2 occlusion group maps $label" python analysis/occlusion/occlusion_group_maps.py "$occ" --centaur_dir "$MASKS" \
      --atlas_dir "$DATA/atlases/lotter2025_mni_freesurfer" --label "$name"
  else
    echo "No merged occlusion folder $occ - step 2 skipped for $label" | tee -a "$LOG"; FAILED+=("occlusion $label")
  fi
  step "4 summary table $label" python analysis/discordant/discordant_summary_table.py --figures "$fig" \
    --asymmetry_tests "$asym/asymmetry_tests.csv" --votes_dir "$votes_out" --label "$name"
  OCC_ARG=(); [[ -f "$occ/group_maps/centaur_shares_per_scan.csv" ]] && OCC_ARG=(--occlusion "$occ/group_maps/centaur_shares_per_scan.csv")
  step "5 by confidence $label" python analysis/discordant/discordant_by_confidence.py \
    --confidence "$fig/visual_read_confidence_groups.csv" --demo_csv "$demo" --votes "$votes" \
    --asymmetry "$asym/asymmetry_per_scan.csv" "${OCC_ARG[@]}" --label "$name" --out_dir "$fig/discordant_by_confidence"
  step "6 amyloid-negative Read + $label" python analysis/discordant/amyloid_negative_read_positive.py \
    --confidence "$fig/visual_read_confidence_groups.csv" --demo_csv "$demo" --votes "$votes" \
    --asymmetry "$asym/asymmetry_per_scan.csv" "${OCC_ARG[@]}" --label "$name" --out_dir "$fig/amyloid_negative_read_positive"
done

echo -e "\n================ done ================" | tee -a "$LOG"
if (( ${#FAILED[@]} )); then echo "FAILED / skipped: ${FAILED[*]}" | tee -a "$LOG"; else echo "All steps ran." | tee -a "$LOG"; fi
echo "Log: $LOG"

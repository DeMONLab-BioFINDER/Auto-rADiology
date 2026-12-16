#!/bin/bash
# SLURM batch job script for Berzelius
# 5-fold CV for the visual_read classifier on the real Gothenburg training pool,
# with an untouched 20% hold-out test split. Mirrors submit_suvr-cv5.sh (the
# regional-SUVR CV5 workflow), swapping --targets/--stratifycvby for the
# classification head.
# --cls_loss softmax pinned explicitly (matches run.py's current default, but
# pinned so this script's own record of what ran doesn't drift if that default
# changes again - see --class_weight_cls in archive/sbatch_scripts/submit_visual-read-cv5-weighted.sh
# for the weighted comparison run).
# Fixed learning rate (--no-lr_scheduler): early stopping only records each fold's best
# epoch, and the final model (submit_visual-read-final.sh, no validation set, fixed LR)
# is then trained for the median of those - same LR in both, so the epoch count carries over.
#
# Usage (from the Auto-rADiology root, Hopper or Ampere login node):
#   sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh [data_type]     default tau_raw_2mm_pts
#   e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_raw_2mm_pts
#        sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_T1MNI_pts
# The data type is part of the output folder name, so runs don't overwrite each other.
# The log ends with "Median best_epoch across folds: N" -> pass N to submit_visual-read-final.sh.
# Pooling: POOL=attention (or avgmax / topk) instead of global average pooling; the run name gets
# "-<POOL>". Same seed and split as the average-pooling run, so the folds are identical and the two
# can be compared scan by scan with archive/results_plotting/compare_cv_runs_oof.py, e.g.
#   POOL=attention sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_T1MNI_pts
# Fewer pooling steps: NPOOLS=3 skips the last max pooling, so attention maps are twice as fine per side
# (MNI 11x13x11 at 16 mm instead of 5x6x5 at 32 mm); the run name gets "-pools3", e.g.
#   POOL=attention NPOOLS=3 sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_T1MNI_pts
# Rotation augmentation: ROT_AUG="<pitch> <roll> <yaw>" (max degrees, training only); the run name
# gets "-rot<pitch>-<roll>-<yaw>". Same folds as the run without it, e.g.
#   ROT_AUG="15 3 3" sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_raw_2mm_pts
# Class balancing: BALANCE=visual_read oversamples Read + scans in training (--balance_sampling_by, inverse class
# frequency, with replacement); the run name gets "-classbal". Same folds, so it compares scan by scan with the
# unbalanced run (archive/results_plotting/compare_cv_runs_oof.py), e.g.
#   POOL=attention BALANCE=visual_read sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_T1MNI_pts
# Leaving a cohort out as an external set: EXCLUDE=OASIS (run name gets "-noOASIS"); the split is made
# without it, so the final run with the same EXCLUDE gets the same train/test split, e.g.
#   POOL=attention EXCLUDE=OASIS sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh tau_T1MNI_pts

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 04:00:00
# 4 h: CVs on Hopper take ~45 min (MNI) to ~1 h (2 mm), ~2 h 20 with rotation augmentation (Nov 2026);
# a short limit lets the scheduler backfill the job sooner. Longer if needed: sbatch -t 08:00:00 ...
#SBATCH -J visual-read-cv5
#SBATCH -o ../logs/visual-read-cv5-slurm-%j.out
#SBATCH -e ../logs/visual-read-cv5-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-cv5.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

DATA_TYPE="${1:-tau_raw_2mm_pts}"
NAME_EXTRA="visual-read-cv5-fixedlr"
POOL="${POOL:-avg}"
NPOOLS="${NPOOLS:-}"  # e.g. NPOOLS=3: skip the last max pooling (finer attention maps); empty = all 4
KW=()
[[ "$POOL" != "avg" ]] && KW+=("\"pool\": \"$POOL\"")
[[ -n "$NPOOLS" ]] && KW+=("\"n_pools\": $NPOOLS")
MODEL_ARGS=()
if (( ${#KW[@]} )); then
  MODEL_ARGS=(--model_kwargs "{$(IFS=,; echo "${KW[*]}")}")
fi
[[ "$POOL" != "avg" ]] && NAME_EXTRA="${NAME_EXTRA}-${POOL}"
[[ -n "$NPOOLS" ]] && NAME_EXTRA="${NAME_EXTRA}-pools${NPOOLS}"
ROT_ARGS=()
if [[ -n "${ROT_AUG:-}" ]]; then
  read -r -a ROT <<< "$ROT_AUG"
  ROT_ARGS=(--rot_aug_deg "${ROT[@]}")
  NAME_EXTRA="${NAME_EXTRA}-rot$(IFS=-; echo "${ROT[*]}")"
fi
EXCLUDE_ARGS=()
if [[ -n "${EXCLUDE:-}" ]]; then  # e.g. EXCLUDE=OASIS: that cohort is left out entirely (an external set)
  read -r -a EXCL <<< "$EXCLUDE"
  EXCLUDE_ARGS=(--exclude_sites "${EXCL[@]}")
  NAME_EXTRA="${NAME_EXTRA}-no$(IFS=-; echo "${EXCL[*]}")"
fi
BALANCE_ARGS=()
if [[ -n "${BALANCE:-}" ]]; then  # e.g. BALANCE=visual_read: oversample the minority class in training
  BALANCE_ARGS=(--balance_sampling_by "$BALANCE")
  [[ "$BALANCE" == "visual_read" ]] && NAME_EXTRA="${NAME_EXTRA}-classbal" || NAME_EXTRA="${NAME_EXTRA}-bal${BALANCE}"
fi
echo "data_type: $DATA_TYPE, pool: $POOL, rotation augmentation: ${ROT_AUG:-off}, balancing: ${BALANCE:-off}"

RUN_LOG=$(mktemp)
python "./run.py" \
  --no-tune \
  --dataset Gothenburg \
  --data_type "$DATA_TYPE" \
  --input_path "$DATA" \
  --targets visual_read \
  --stratifycvby site,visual_read \
  --train_size 0.80 \
  --val_size 0.00 \
  --test_size 0.20 \
  --run_kfold_cv \
  --n_splits 5 \
  --es_patience 15 \
  --es_min_delta 0.001 \
  --cls_loss softmax \
  --no-lr_scheduler \
  --model_name_extra "$NAME_EXTRA" \
  "${MODEL_ARGS[@]}" \
  "${ROT_ARGS[@]}" \
  "${EXCLUDE_ARGS[@]}" \
  "${BALANCE_ARGS[@]}" \
  2>&1 | tee "$RUN_LOG"
RUN_STATUS=${PIPESTATUS[0]}

# Figures are a separate, non-fatal step: a plotting bug shouldn't mark this (expensive,
# GPU) training job as failed. See analysis/performance/plot_cv_summary.py.
RUN_DIR=$(grep -m1 '^Output directory created at: ' "$RUN_LOG" | sed 's/^Output directory created at: //')
rm -f "$RUN_LOG"

if [[ $RUN_STATUS -ne 0 ]]; then
  echo "run.py exited with status $RUN_STATUS; skipping figure generation."
elif [[ -z "$RUN_DIR" ]]; then
  echo "WARNING: could not determine run output directory; skipping figure generation."
else
  echo "Generating figures for $RUN_DIR ..."
  python analysis/performance/plot_cv_summary.py "$RUN_DIR" \
    || echo "WARNING: figure generation failed (training results are unaffected)."
fi

exit $RUN_STATUS

#!/bin/bash
# SLURM batch job script for Berzelius
# Final visual_read model: retrain on the full 80% training pool for a fixed
# number of epochs, then evaluate once on the untouched 20% hold-out test set.
# Mirrors submit_suvr-final.sh (the regional-SUVR final-model workflow):
# Fixed learning rate, no validation set, last epoch kept. The epoch count comes from
# submit_visual-read-cv5.sh (also fixed LR): its "Median best_epoch across folds" for the
# same data type. --cls_loss softmax pinned so the head matches that CV run.
#
# Usage (from the Auto-rADiology root, Hopper or Ampere login node):
#   sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh <data_type> <epochs> [train_seed]
#   e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh tau_raw_2mm_pts 40
#        sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh tau_T1MNI_pts 52
# epochs = that data type's own "Median best_epoch across folds" from submit_visual-read-cv5.sh.
# train_seed only changes weight initialisation / shuffling / augmentation; the train/test split
# stays on --seed 42, so the test set is identical and the runs can be compared scan by scan.
# Pooling: POOL=attention (or avgmax / topk) instead of global average pooling, with the epochs from
# the CV run with the same POOL; the run name gets "-<POOL>". e.g.
#   POOL=attention sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh tau_T1MNI_pts 17
# NPOOLS=3 (fewer pooling steps, as in the CV run) works the same way; run name gets "-pools3".
# The AVID and occlusion scripts need the same POOL=... (and NPOOLS=...) to rebuild the model.
# Rotation augmentation: ROT_AUG="<pitch> <roll> <yaw>" as in the CV run (epochs from that CV run);
# the run name gets "-rot...". Training only, so the AVID / occlusion scripts need nothing extra.
#   ROT_AUG="15 3 3" sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh tau_raw_2mm_pts <epochs>
# EXCLUDE=OASIS leaves that cohort out (as in the CV run with the same EXCLUDE; run name gets "-noOASIS").
# BALANCE=visual_read: class-balanced sampling as in the CV run with the same BALANCE (run name gets "-classbal"),
# with the epochs from that CV run, e.g.
#   POOL=attention BALANCE=visual_read sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh tau_T1MNI_pts <epochs>

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 6:00:00
#SBATCH -J visual-read-final
#SBATCH -o ../logs/visual-read-final-slurm-%j.out
#SBATCH -e ../logs/visual-read-final-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

DATASET=Gothenburg
DATA_TYPE="$1"
EPOCHS="$2"
if [[ -z "$DATA_TYPE" || -z "$EPOCHS" ]]; then
  echo "Usage: sbatch sbatch_scripts/visual_read/train/submit_visual-read-final.sh <data_type> <epochs> [train_seed]  (epochs from submit_visual-read-cv5.sh)"
  exit 1
fi
TRAIN_SEED="${3:-}"
SEED_ARGS=()
NAME_EXTRA="visual-read-final-${EPOCHS}"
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
if [[ -n "$TRAIN_SEED" ]]; then
  SEED_ARGS=(--train_seed "$TRAIN_SEED")
  NAME_EXTRA="${NAME_EXTRA}-seed${TRAIN_SEED}"
fi
BALANCE_ARGS=()
if [[ -n "${BALANCE:-}" ]]; then  # e.g. BALANCE=visual_read: oversample the minority class in training
  BALANCE_ARGS=(--balance_sampling_by "$BALANCE")
  [[ "$BALANCE" == "visual_read" ]] && NAME_EXTRA="${NAME_EXTRA}-classbal" || NAME_EXTRA="${NAME_EXTRA}-bal${BALANCE}"
fi
echo "data_type: $DATA_TYPE, epochs: $EPOCHS, train_seed: ${TRAIN_SEED:-same as split seed}, pool: $POOL, rotation augmentation: ${ROT_AUG:-off}, balancing: ${BALANCE:-off}"

RUN_LOG=$(mktemp)
python ./run.py \
  --no-tune \
  --dataset "$DATASET" \
  --data_type "$DATA_TYPE" \
  --input_path "$DATA" \
  --targets visual_read \
  --stratifycvby site,visual_read \
  --train_size 0.80 \
  --val_size 0.00 \
  --test_size 0.20 \
  --epochs "$EPOCHS" \
  --cls_loss softmax \
  --model_name_extra "$NAME_EXTRA" \
  "${SEED_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${ROT_ARGS[@]}" \
  "${EXCLUDE_ARGS[@]}" \
  "${BALANCE_ARGS[@]}" \
  2>&1 | tee "$RUN_LOG"
RUN_STATUS=${PIPESTATUS[0]}

# Figures are a separate, non-fatal step: a plotting bug shouldn't mark this (expensive,
# GPU) training job as failed. See analysis/performance/plot_visual_read_results.py
# (not plot_heldout_test_results.py - that one's regional-SUVR-only: scatter/Bland-Altman
# panels don't apply to a binary classifier).
RUN_DIR=$(grep -m1 '^Output directory created at: ' "$RUN_LOG" | sed 's/^Output directory created at: //')
rm -f "$RUN_LOG"

if [[ $RUN_STATUS -ne 0 ]]; then
  echo "run.py exited with status $RUN_STATUS; skipping figure generation."
elif [[ -z "$RUN_DIR" ]]; then
  echo "WARNING: could not determine run output directory; skipping figure generation."
else
  echo "Generating figures for $RUN_DIR ..."
  python analysis/performance/plot_visual_read_results.py "$RUN_DIR" --dataset "$DATASET" \
    || echo "WARNING: figure generation failed (training results are unaffected)."
fi

exit $RUN_STATUS

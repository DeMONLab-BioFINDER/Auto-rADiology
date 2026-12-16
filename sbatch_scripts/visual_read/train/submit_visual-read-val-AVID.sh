#!/bin/bash
# SLURM batch job script for Berzelius
# Zero-shot evaluation of the visual_read classifier on the real AVID unseen
# test set, using the trained final model from submit_visual-read-final.sh.
# Mirrors submit_suvr-val-AVID.sh (the regional-SUVR AVID validation workflow).
#
# --cls_loss softmax pinned to match the head shape (2 logits) the final model
# was actually trained with - src/validation.py rebuilds the architecture from
# this flag before loading the checkpoint, so a mismatch here means a shape
# error (or worse, a silent strict=False partial load) rather than a real
# evaluation. Keep in sync with whichever --cls_loss the source
# submit_visual-read-final*.sh run used.

# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/visual_read/train/submit_visual-read-val-AVID.sh <best_model_folder_name> [data_type]   default tau_raw
#   e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-val-AVID.sh <2mm final run folder> tau_raw_2mm_pts
# data_type must be the one the final model was trained on.
# For a model trained with POOL=attention (and/or NPOOLS=3), submit with the same POOL=... NPOOLS=... in front.

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -J AVID-unseen-visual-read
#SBATCH -o ../logs/AVID-unseen-visual-read-slurm-%j.out
#SBATCH -e ../logs/AVID-unseen-visual-read-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/train/submit_visual-read-val-AVID.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

BEST_MODEL_FOLDER="$1"
if [[ -z "$BEST_MODEL_FOLDER" ]]; then
  echo "Usage: sbatch sbatch_scripts/visual_read/train/submit_visual-read-val-AVID.sh <best_model_folder_name> [data_type]"
  exit 1
fi
DATA_TYPE="${2:-tau_raw}"
POOL="${POOL:-avg}"
NPOOLS="${NPOOLS:-}"  # e.g. NPOOLS=3: skip the last max pooling (finer attention maps); empty = all 4
KW=()
[[ "$POOL" != "avg" ]] && KW+=("\"pool\": \"$POOL\"")
[[ -n "$NPOOLS" ]] && KW+=("\"n_pools\": $NPOOLS")
MODEL_ARGS=()
if (( ${#KW[@]} )); then
  MODEL_ARGS=(--model_kwargs "{$(IFS=,; echo "${KW[*]}")}")
fi
echo "data_type: $DATA_TYPE"

DATASET="${DATASET:-AVID_unseen}"  # or a cohort the run left out, e.g. DATASET=OASIS_unseen (needs data/demo_OASIS_unseen.csv)

RUN_LOG=$(mktemp)
python "./run_val.py" \
  --dataset "$DATASET" \
  --best_model_folder "$BEST_MODEL_FOLDER" \
  --model CNN3D \
  --data_type "$DATA_TYPE" \
  --input_path "$DATA" \
  --targets visual_read \
  --cls_loss softmax \
  --few_shot 0 \
  "${MODEL_ARGS[@]}" \
  2>&1 | tee "$RUN_LOG"
RUN_STATUS=${PIPESTATUS[0]}

# Figures are a separate, non-fatal step: a plotting bug shouldn't mark this (expensive,
# GPU) validation job as failed. See analysis/performance/plot_visual_read_results.py (not
# plot_unseen_validation_results.py - that one's regional-SUVR-only: scatter/Bland-Altman
# panels don't apply to a binary classifier).
# For run_val.py, "Output directory created at:" is <best_model_folder>/validation - exactly
# what plot_visual_read_results.py's run_dir expects, and only produced for --few_shot 0
# (zero-shot) runs.
RUN_DIR=$(grep -m1 '^Output directory created at: ' "$RUN_LOG" | sed 's/^Output directory created at: //')
rm -f "$RUN_LOG"

if [[ $RUN_STATUS -ne 0 ]]; then
  echo "run_val.py exited with status $RUN_STATUS; skipping figure generation."
elif [[ -z "$RUN_DIR" ]]; then
  echo "WARNING: could not determine run output directory; skipping figure generation."
else
  # RUN_DIR is the absolute <run>/validation; the plot script wants the run folder itself
  # (a bare folder name would be looked up relative to the repo, not results/).
  echo "Generating figures for $(dirname "$RUN_DIR") (dataset $DATASET) ..."
  python analysis/performance/plot_visual_read_results.py "$(dirname "$RUN_DIR")" --dataset "$DATASET" \
    || echo "WARNING: figure generation failed (validation results are unaffected)."
fi

exit $RUN_STATUS

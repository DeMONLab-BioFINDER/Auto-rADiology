#!/bin/bash
# SLURM batch job script for Berzelius
# Final regional SUVR model: retrain on the full 80% training pool for a fixed number of epochs, then the
# held-out test figures.
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/suvr/train/submit_suvr-final.sh [epochs]     default 47
# 47 is what the May 2026 model used; for a new model take the epoch count from your own CV run
# (submit_suvr-cv5.sh, fixed learning rate since Dec 2026: its "Median best_epoch across folds"). The run folder is named ..._mse-final-<epochs>_<date>.

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 6:00:00
#SBATCH -J mse-final
#SBATCH -o ../logs/mse-final-slurm-%j.out
#SBATCH -e ../logs/mse-final-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/suvr/train/submit_suvr-final.sh ..."; exit 1; }

DATASET=Gothenburg
EPOCHS="${1:-47}"

RUN_LOG=$(mktemp)
python ./run.py \
  --no-tune \
  --dataset "$DATASET" \
  --data_type tau_raw \
  --targets MetaTemporal,MesialTemporal,Frontal,TemporoParietal \
  --stratifycvby site,Universal \
  --reg_loss mse \
  --train_size 0.80 \
  --val_size 0.00 \
  --test_size 0.20 \
  --epochs "$EPOCHS" \
  --model_name_extra "mse-final-$EPOCHS" \
  2>&1 | tee "$RUN_LOG"
RUN_STATUS=${PIPESTATUS[0]}

# Figures are a separate, non-fatal step: a plotting bug shouldn't mark this (expensive,
# GPU) training job as failed. See analysis/suvr_model/plot_heldout_test_results.py.
RUN_DIR=$(grep -m1 '^Output directory created at: ' "$RUN_LOG" | sed 's/^Output directory created at: //')
rm -f "$RUN_LOG"

if [[ $RUN_STATUS -ne 0 ]]; then
  echo "run.py exited with status $RUN_STATUS; skipping figure generation."
elif [[ -z "$RUN_DIR" ]]; then
  echo "WARNING: could not determine run output directory; skipping figure generation."
else
  echo "Generating figures for $RUN_DIR ..."
  python analysis/suvr_model/plot_heldout_test_results.py "$RUN_DIR" --dataset "$DATASET" \
    || echo "WARNING: figure generation failed (training results are unaffected)."
fi

exit $RUN_STATUS
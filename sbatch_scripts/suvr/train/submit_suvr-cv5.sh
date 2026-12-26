#!/bin/bash
# SLURM batch job script for Berzelius
# Regional SUVR model: 5-fold CV on the 80% training pool, with an untouched 20% hold-out test split.
# Fixed learning rate (--no-lr_scheduler, Dec 2026), like submit_visual-read-cv5.sh: early stopping only records
# each fold's best epoch, and the final model (submit_suvr-final.sh, no validation set, so never a scheduler) is
# trained for the median of those, so the epoch count carries over. The May 2026 CV (mse-cv5_...) still used the
# scheduler. The log ends with "Median best_epoch across folds: N" -> sbatch submit_suvr-final.sh N
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/suvr/train/submit_suvr-cv5.sh

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 12:00:00
#SBATCH -J mse-cv5-fixedlr
#SBATCH -o ../logs/mse-cv5-fixedlr-slurm-%j.out
#SBATCH -e ../logs/mse-cv5-fixedlr-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/suvr/train/submit_suvr-cv5.sh ..."; exit 1; }

RUN_LOG=$(mktemp)
python "./run.py" \
  --no-tune \
  --dataset Gothenburg \
  --data_type tau_raw \
  --targets MetaTemporal,MesialTemporal,Frontal,TemporoParietal \
  --stratifycvby site,Universal \
  --reg_loss mse \
  --train_size 0.80 \
  --val_size 0.00 \
  --test_size 0.20 \
  --run_kfold_cv \
  --n_splits 5 \
  --es_patience 15 \
  --es_min_delta 0.001 \
  --no-lr_scheduler \
  --model_name_extra mse-cv5-fixedlr \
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
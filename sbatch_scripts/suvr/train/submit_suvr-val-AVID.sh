#!/bin/bash
# SLURM batch job script for Berzelius
# Zero-shot evaluation of a final regional SUVR model on the AVID set (never seen in training), then its figures.

# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/suvr/train/submit_suvr-val-AVID.sh <final run folder>
# A run folder name without a leading / is looked up in <proj>/results. Settings: DATA (default ../data).

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -J AVID_unseen_eval
#SBATCH -o ../logs/AVID-unseen-eval-slurm-%j.out
#SBATCH -e ../logs/AVID-unseen-eval-slurm-%j.err

# Load environment
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/suvr/train/submit_suvr-val-AVID.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

RUN_ARG="$1"
[[ -n "$RUN_ARG" ]] || { echo "Usage: sbatch sbatch_scripts/suvr/train/submit_suvr-val-AVID.sh <final run folder>"; exit 1; }
if [[ "$RUN_ARG" = /* ]]; then RUN="$RUN_ARG"; else RUN="$(cd .. && pwd)/results/$RUN_ARG"; fi
[[ -d "$RUN" ]] || { echo "No such run folder: $RUN"; exit 1; }

RUN_LOG=$(mktemp)
python "./run_val.py" \
  --dataset AVID_unseen \
  --best_model_folder "$RUN" \
  --model CNN3D \
  --data_type tau_raw \
  --input_path "$DATA" \
  --targets MetaTemporal,MesialTemporal,Frontal,TemporoParietal \
  --few_shot 0 \
  2>&1 | tee "$RUN_LOG"
RUN_STATUS=${PIPESTATUS[0]}

# Figures are a separate, non-fatal step: a plotting bug shouldn't mark this (expensive,
# GPU) validation job as failed. See analysis/suvr_model/plot_unseen_validation_results.py.
# For run_val.py, "Output directory created at:" is <best_model_folder>/validation - exactly
# what --final_run_dir expects, and only produced for --few_shot 0 (zero-shot) runs.
RUN_DIR=$(grep -m1 '^Output directory created at: ' "$RUN_LOG" | sed 's/^Output directory created at: //')
rm -f "$RUN_LOG"

if [[ $RUN_STATUS -ne 0 ]]; then
  echo "run_val.py exited with status $RUN_STATUS; skipping figure generation."
elif [[ -z "$RUN_DIR" ]]; then
  echo "WARNING: could not determine run output directory; skipping figure generation."
else
  echo "Generating figures for $RUN_DIR ..."
  python analysis/suvr_model/plot_unseen_validation_results.py --final_run_dir "$RUN_DIR" \
    || echo "WARNING: figure generation failed (validation results are unaffected)."
fi

exit $RUN_STATUS
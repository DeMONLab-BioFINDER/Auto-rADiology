#!/bin/bash
# SLURM batch job script for Berzelius HOPPER (H200) - submit from a
# berzelius-hopper login node (berzelius-hopper.nsc.liu.se), not the Ampere one.
#
# Occlusion maps for hand-picked scans (e.g. a confident positive, a confident
# negative and a discrepant case), inside the head only (--vis_brain_bbox).
# Pick the IDs from <best_model_folder>/analysis/test/confidence/visual_read_confidence_groups.csv
# (column ID_ind, with prob and group) or visual_read_confidently_wrong_cases.csv,
# written by analysis/confidence/analyze_model_confidence_visual_read.py.
# target: prob = drop in probability (default), logit = drop in the model's log-odds, needed for
# very confident scans (P ~1 or ~0), where the probability cannot move and the map is noise.
# Maps go to <best_model_folder>/validation/visualization/occlusion_cases_<target>_<fill>_mask<M>_ov<O>.
# The folder is kept between jobs: new scans are added, scans already in it are skipped (no GPU time
# spent again; FORCE=1 redoes them), summary.csv gets the new rows and the group average covers every
# scan in the folder. Each setting writes straight into its own folder, so jobs with different settings
# can run at the same time; two jobs with the SAME settings on the same model still share a folder
# (and its summary.csv) - wait for one to finish.
#
# Usage (from the Auto-rADiology root):
#   sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh <best_model_folder_name> <ID1,ID2,...> [target] [mask_size] [overlap] [fill]
# Defaults: target prob, mask 4, overlap 0.5, fill median_brain (the scan's median inside the head;
# maps made before 2026-11-11 used gaussian - pass gaussian as the 6th argument to match those).
#   e.g. sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh <folder> 2021,201,1922 logit
# Input images: set DATA_TYPE to the data type the model was trained on (default tau_raw), e.g.
#   DATA_TYPE=tau_T1MNI_pts sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh <folder> <IDs> logit
# External set (zero-shot, scans from data/demo_<dataset>.csv): set DATASET, e.g.
#   DATASET=AVID_unseen DATA_TYPE=tau_raw_2mm_pts sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh <folder> <AVID IDs> logit
# Those maps go to .../occlusion_cases_<DATASET>_<target>_..., next to the test-set ones.
# Pick AVID IDs from <folder>/validation/External_validation_AVID_unseen__*_zeroshot_results.csv.
# For a model trained with POOL=attention (and/or NPOOLS=3), put the same POOL=... NPOOLS=... in front.
# Time: ~6 min per scan.

#SBATCH -A berzelius-2026-231
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -J vis-occlusion-cases
#SBATCH -o ../logs/vis-occlusion-cases-slurm-%j.out
#SBATCH -e ../logs/vis-occlusion-cases-slurm-%j.err

# Load environment (Hopper module name)
module load Miniforge3/25.3.1-0 2>/dev/null || module load Miniforge3/24.7.1-2-hpc1-bdist  # Hopper name, else Ampere
mamba activate ai-pet

# Run from the Auto-rADiology root (see sbatch_scripts/README.md); SLURM logs go to ../logs (<proj>/logs).
[[ -f run.py && -d sbatch_scripts ]] || { echo "Run from the Auto-rADiology root, e.g. sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh ..."; exit 1; }
DATA="${DATA:-$(cd .. && pwd)/data}"   # folder with <data_type>/, demo*.csv, masks/

BEST_MODEL_FOLDER="$1"
SUBJECT_IDS="$2"
if [[ -z "$BEST_MODEL_FOLDER" || -z "$SUBJECT_IDS" ]]; then
  echo "Usage: sbatch sbatch_scripts/visual_read/occlusion/submit_occlusion-cases.sh <best_model_folder_name> <ID1,ID2,...> [target] [mask_size] [overlap] [fill]"
  exit 1
fi
TARGET="${3:-prob}"
MASK_SIZE="${4:-4}"
OVERLAP="${5:-0.5}"
FILL="${6:-median_brain}"
DATA_TYPE="${DATA_TYPE:-tau_raw}"
DATASET="${DATASET:-Gothenburg}"
POOL="${POOL:-avg}"
NPOOLS="${NPOOLS:-}"  # e.g. NPOOLS=3: skip the last max pooling (finer attention maps); empty = all 4
KW=()
[[ "$POOL" != "avg" ]] && KW+=("\"pool\": \"$POOL\"")
[[ -n "$NPOOLS" ]] && KW+=("\"n_pools\": $NPOOLS")
MODEL_ARGS=()
if (( ${#KW[@]} )); then
  MODEL_ARGS=(--model_kwargs "{$(IFS=,; echo "${KW[*]}")}")
fi

# Relative folder names resolve under <proj_path>/results, same as src/params.py does.
VIS_DIR=$(python -c "
import os, sys
from src.params import parse_arguments
sys.argv = ['x', '--best_model_folder', '$BEST_MODEL_FOLDER']
print(os.path.join(parse_arguments().output_path, 'visualization'))
" | tail -n 1)
DATASET_TAG=""
[[ "$DATASET" != "Gothenburg" ]] && DATASET_TAG="${DATASET}_"
OUT_NAME="occlusion_cases_${DATASET_TAG}${TARGET}_${FILL}_mask${MASK_SIZE}_ov${OVERLAP}"
RUN_DIR="$VIS_DIR/$OUT_NAME"
# Skip scans whose maps are already in the folder (FORCE=1 to redo them)
if [[ "${FORCE:-0}" != "1" && -d "$RUN_DIR" ]]; then
  TODO=()
  IFS=, read -r -a ALL_IDS <<< "$SUBJECT_IDS"
  for id in "${ALL_IDS[@]}"; do
    if [[ -f "$RUN_DIR/${id}_occlusion_class.nii.gz" ]]; then echo "ID $id: already in $RUN_DIR, skipped"
    else TODO+=("$id"); fi
  done
  if (( ${#TODO[@]} == 0 )); then echo "All scans already done; nothing to run."; exit 0; fi
  SUBJECT_IDS=$(IFS=,; echo "${TODO[*]}")
fi
echo "Dataset $DATASET, data type $DATA_TYPE, subjects $SUBJECT_IDS, target $TARGET, mask $MASK_SIZE, overlap $OVERLAP, fill $FILL"

nvidia-smi --query-gpu=name,memory.total --format=csv

RUN_STATUS=0
START=$SECONDS
python ./run_vis.py \
  --dataset "$DATASET" \
  --best_model_folder "$BEST_MODEL_FOLDER" \
  --model CNN3D \
  --data_type "$DATA_TYPE" \
  --input_path "$DATA" \
  --targets visual_read \
  --cls_loss softmax \
  --visualization_name occlusion \
  --vis_img_list "$SUBJECT_IDS" \
  --vis_mask_size "$MASK_SIZE" \
  --vis_overlap "$OVERLAP" \
  --vis_n_batch 16 \
  --vis_occlusion_mode "$FILL" \
  --vis_brain_bbox \
  --vis_occlusion_target "$TARGET" \
  --vis_out_name "$OUT_NAME" \
  "${MODEL_ARGS[@]}" \
  || RUN_STATUS=$?
ELAPSED=$((SECONDS - START))
echo "[timing] ${ELAPSED}s = $((ELAPSED / 60)) min for all subjects"

[[ -d "$RUN_DIR" ]] && echo "maps saved in $RUN_DIR"

exit $RUN_STATUS

# sbatch_scripts: jobs on Berzelius

For the visual-read model, the main way to run an experiment is the Snakemake workflow (see the main
[README](../README.md)). It uses two of these scripts itself, marked **Snakemake** below. The others run single
steps by hand.

## How to run them

- **Always from the Auto-rADiology root**, e.g. `sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh <run>`.
  The scripts check this and stop with a message otherwise.
- **Logs** go to `<proj>/logs/` (`../logs` from the root). Make that folder once: `mkdir -p ../logs`. If it is
  missing, SLURM can't write the log and the job fails without one.
- **Data** comes from `<proj>/data` (`../data`). To use another folder, put `DATA=<folder>` in front of the command.
- **Run folders** can be given as a full path or as a name in `<proj>/results/`.
- Each script's header says what it does, its settings and an example command.

## Visual-read model

| Folder | Script | What it does |
| --- | --- | --- |
| [visual_read/train/](visual_read/train/) | `submit_visual-read-cv5.sh` | 5-fold cross-validation on the training pool. The log ends with the median best epoch, for the final model. |
| | `submit_visual-read-final.sh` | Final model on the whole training pool for a fixed number of epochs, then the held-out test set. |
| | `submit_visual-read-val-AVID.sh` | Evaluate a final model on AVID as it is (zero-shot). |
| [visual_read/analysis/](visual_read/analysis/) | `run_visual-read-analysis.sh` | **Snakemake.** Every standard analysis of one final model, test set and each external set. Can also run without SLURM (`bash ...`). |
| | `run_discordant-followup.sh` | The follow-up questions about the discordant scans. Needs the main analysis and the occlusion maps first. |
| | `submit_case-viewers.sh` | Browser pages for going through the discordant scans one by one. |
| | `submit_asymmetry-all-regions.sh` | Left-right asymmetry in every CenTauR region. |
| [visual_read/occlusion/](visual_read/occlusion/) | `submit_occlusion-all.sh` | **Snakemake.** Occlusion maps of every scan in a set, split over parallel jobs. |
| | `submit_occlusion-cases.sh` | Occlusion maps of a few chosen scans. |
| [visual_read/voxelwise/](visual_read/voxelwise/) | `submit_voxelwise-visual-read.sh` | Average Read + and Read − scans and their difference (no model needed). |
| | `submit_voxelwise-stats.sh` | Voxelwise statistics for one final model (Snakemake runs the same analysis in its own rule). |
| | `submit_voxelwise-discordant.sh` | Voxelwise maps of the discordant scans. |

The training scripts are for one-off variants (other inputs, pooling, augmentation). Their defaults differ from
the workflow's, so use the workflow for the main models.

## Regional SUVR model

| Folder | Script | What it does |
| --- | --- | --- |
| [suvr/train/](suvr/train/) | `submit_suvr-cv5.sh` | 5-fold cross-validation. |
| | `submit_suvr-final.sh [epochs]` | Final model (default 47 epochs), then the held-out test figures. |
| | `submit_suvr-val-AVID.sh <run>` | Evaluate a final model on AVID (zero-shot), then its figures. |

Analysis jobs for the SUVR model will go in `suvr/analysis/`.

Older scripts (training variants that were not adopted, data conversion and QC jobs) are in
[archive/sbatch_scripts/](../archive/sbatch_scripts/).

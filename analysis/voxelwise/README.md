# voxelwise: where in the brain do the groups differ?

These scripts compare scans voxel by voxel (a voxel is one small cube of the image), instead of per region.

| Script | What it answers | Run by |
|---|---|---|
| [voxelwise_visual_read.py](voxelwise_visual_read.py) | What does the average Read + scan look like, the average Read − scan, and where do they differ? Uses all scans with a visual read; does not need a model. | [submit_voxelwise-visual-read.sh](../../sbatch_scripts/visual_read/voxelwise/submit_voxelwise-visual-read.sh) |
| [voxelwise_stats_visual_read.py](voxelwise_stats_visual_read.py) | Statistical tests on the maps (permutation tests with TFCE). For example: does the model output follow tau in places beyond what the visual read explains? And where do discordant scans differ? | Snakemake (statistics), [submit_voxelwise-stats.sh](../../sbatch_scripts/visual_read/voxelwise/submit_voxelwise-stats.sh), [submit_voxelwise-discordant.sh](../../sbatch_scripts/visual_read/voxelwise/submit_voxelwise-discordant.sh) |

Examples (from the repo root on Berzelius):

```bash
# average Read + / Read - maps on the model inputs, unsmoothed
sbatch sbatch_scripts/visual_read/voxelwise/submit_voxelwise-visual-read.sh
# the same in SUVR, with the inferior cerebellar grey matter as reference (as in Karagianni 2026 / CenTauR)
sbatch sbatch_scripts/visual_read/voxelwise/submit_voxelwise-visual-read.sh 0 ../data/masks/voi_CerebGry_tau_2mm.nii
# statistics for one finished model, test set and AVID
sbatch sbatch_scripts/visual_read/voxelwise/submit_voxelwise-stats.sh <final_run_folder>
```

**Outputs:**

- `voxelwise_visual_read.py` writes to `<proj_path>/results/checks/voxelwise/`.
- The statistics go into the run folder: `<run>/analysis/<set>/voxelwise/voxelwise_stats/` and `<run>/analysis/<set>/voxelwise/voxelwise_discordant/`.

To look at a difference map in 3D in the browser, see [viewers/](../viewers/README.md).

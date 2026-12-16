# occlusion: which parts of the brain does the model use?

Occlusion covers one small block of the scan at a time and checks how much the model's output drops. A big drop means the model relied on that part of the brain. This is done for every scan, then averaged per group.

| Script | What it does | Run by |
|---|---|---|
| [merge_occlusion_chunks.py](merge_occlusion_chunks.py) | The occlusion maps are made in chunks on several GPUs ([submit_occlusion-all.sh](../../sbatch_scripts/visual_read/occlusion/submit_occlusion-all.sh)). This joins the chunks into one set. | Snakemake (occlusion) |
| [occlusion_group_maps.py](occlusion_group_maps.py) | Average maps per group (e.g. Read +, Read −, Model − / Read +), and how much of the drop falls in each CenTauR region, with tests between groups. | Snakemake (occlusion), run_discordant-followup.sh |

Snakemake runs the whole chain for you (see the main [README](../../README.md)).

**Outputs:** inside the run folder. The per-scan maps are in `<run>/validation/visualization/occlusion_all_*/` and stay on Berzelius; the group maps and region tables go to `<run>/analysis/<set>/occlusion/` and are the ones for figures.

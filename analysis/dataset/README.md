# dataset: what is in the data?

These scripts describe the data and the regions. Only `check_excluded_regions.py` looks at the model.

| Script | What it answers | Run by |
|---|---|---|
| [describe_dataset.py](describe_dataset.py) | Who is in the data: numbers per site, age, sex, diagnosis, APOE, amyloid, visual read. Plain description, no tests. | run_visual-read-analysis.sh |
| [check_excluded_regions.py](check_excluded_regions.py) | Does the model use regions that the FDA reading rule says to ignore (mesial temporal, frontal)? | run_visual-read-analysis.sh |
| [plot_fda_regions.py](plot_fda_regions.py) | A picture of the FDA visual-read regions in MNI space, for figures only (no analysis uses it). Downloads the atlases the first time. | by hand: `python analysis/dataset/plot_fda_regions.py` |
| [postmortem_overlap.py](postmortem_overlap.py) | How many of our ADNI / NACC subjects have post-mortem (ABC) data? Within one cohort only; counts on screen, no files, no IDs. | by hand, see the script's docstring |
| [inspect_scans.py](inspect_scans.py) | Look at a few scans by ID: everything known about them, and slices next to a "twin" scan with the same amount of tau but the opposite read. | by hand, see below |

```bash
# on Berzelius, from the repo root
python analysis/dataset/inspect_scans.py 54 235 16 \
    --input_path ../data --data_type tau_T1MNI_pts \
    --runs <run_dir>
```

**Outputs:** when the analysis driver runs them, `describe_dataset.py` and `check_excluded_regions.py` write into the model's run
folder (`<run>/analysis/<set>/dataset/dataset_description/` and `.../dataset/excluded_regions/`), so each model keeps its
own copy. Run by hand, they and the other scripts write to `<proj_path>/results/` (outside the repo):
`dataset_description/`, `excluded_regions/`, `fda_regions/` and `scan_inspection/`.

`inspect_scans.py` output shows scan IDs and images. It is for looking at on Berzelius, not for slides.

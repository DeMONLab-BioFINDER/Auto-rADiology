# viewers: look at scans and maps in the browser

These scripts make `.html` pages that you open in a browser. They show the brain with NiiVue, a brain viewer that runs in the browser. The images are built into the page, so nothing is uploaded anywhere.

| Script | What it makes | Run by |
|---|---|---|
| [make_case_viewer.py](make_case_viewer.py) | One page per scan, three linked brains: left, the scan as readers saw it (SUVR in the readers' colour scale); middle, what the model saw (its input with the occlusion map on top); right, a reading guide on the scan: the TAUVID temporal lobe quadrants (default), the FDA regions (atlas approximation, also in 3D) or the CenTauR regions. | [submit_case-viewers.sh](../../sbatch_scripts/visual_read/analysis/submit_case-viewers.sh) |
| [make_case_review.py](make_case_review.py) | One review page for the discordant scans: a row per scan with a link to its case page and the review questions. The scan's numbers stay hidden until you tick 'show numbers', so you can judge blind first. | submit_case-viewers.sh |
| [make_niivue_viewer.py](make_niivue_viewer.py) | A 3D viewer for a voxelwise difference map (from [voxelwise/](../voxelwise/README.md)), with the FDA regions as an optional layer. | by hand, see below |

```bash
python analysis/viewers/make_niivue_viewer.py \
    --difference <folder>/difference_read_pos_minus_neg.nii.gz \
    --regions <proj_path>/results/fda_regions/fda_regions_MNI152NLin2009cAsym.nii.gz \
    --out <folder>/niivue_difference.html
```

`submit_case-viewers.sh` writes the case pages to `<run>/analysis/<set>/viewers/{discordant,split}/` and the review pages to `<run>/analysis/case_review.html` and `split_review.html`.

The case pages contain individual scans. Open them on Berzelius (Firefox in ThinLinc) and don't copy them off the cluster.

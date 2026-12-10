# tests/

Checks that the code still does what it did, on fake data (no real scans, no GPU, nothing written to `results/`).

```bash
pytest -m "not slow"     # rule tests, ~5 s
pytest                   # everything, ~5 min (includes the whole pipeline)
```

Needs `pytest` in the environment (`pip install pytest`).

## What is checked

**`test_rules.py`: rules that must always hold** (fast):

- Splits: train and test never share a scan or a person; the read-positive share and the cohorts are kept in the test set; the same seed gives the same split; every scan is validated exactly once across the CV folds.
- Loss: softmax head → cross-entropy, single-logit head → BCE, SUVR targets → SmoothL1 / MSE (with the given beta).
- Decision rule: Model + means probability above 0.5; AUC and accuracy match scikit-learn.
- Model: two logits per scan with average and attention pooling; it can learn 8 scans; a checkpoint saves and loads to identical predictions, and loading into a different architecture fails loudly.
- Data: `--input_path` is the data folder and the images are in `<input_path>/<data_type>`; every scan ID loads its own image (also across batch files); augmentation is only a left-right mirror.

**`test_pipeline_golden.py`: same results** (slow). `pipeline.py` runs the Snakemake experiment step by step on fake data, with the same commands and settings as `workflow/rules/` (config exclude=OASIS, external sets OASIS + AVID). It covers splitting, 5-fold CV, the final model, zero-shot evaluation, the plots, and every step of `sbatch_scripts/run_visual-read-analysis.sh`. Every CSV it writes (176 files) must match `golden/`: same files, same columns, and numbers equal to about 6 significant digits. Not covered: occlusion maps and voxelwise statistics.

## When a test fails

- **A rule test failed:** something basic broke (leakage, wrong loss, wrong image for an ID, ...). Fix the code.
- **The golden test failed:** some result changed. It lists each changed file and the first differing value.
  - If you didn't mean to change results, it's a bug in the refactor.
  - If you did (new column, a fixed bug), check that only the expected files changed, then save the new results with
    `pytest -m slow --update-golden` and commit `tests/golden/` with a message saying why.
- **If you change a Snakemake rule's command**, change the matching step in `pipeline.py` too.

## Files

- `fake_data.py`: writes the fake dataset: demographics, cached tensors, "original" pkl images, masks and reader votes.
  Read-positive scans have a hot spot on one or both sides. A few reads disagree with the image, so the model makes some mistakes.
- `launch.py`: copies the code into a throw-away project folder laid out like Berzelius, and runs scripts there on the CPU.
- `pipeline.py`: the Snakemake steps.
- `golden/`: the expected CSVs, from fake data only, so it holds no real IDs or results.

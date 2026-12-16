# confidence: how sure is the model, and can we trust that?

The model gives every scan a number between 0 and 1. Close to 0 or 1 means it is sure; close to 0.5 means it is unsure.

[analyze_model_confidence_visual_read.py](analyze_model_confidence_visual_read.py) answers three questions:

1. How sure is the model, across all scans?
2. When it is sure, is it also more often right? (Can its confidence be trusted?)
3. Are the unsure scans the ones you would expect from biology, for example scans with an amount of tau close to the positive/negative border?

The cut-offs for "sure" and "unsure" were fixed before looking at the results.

**Run by:** [run_visual-read-analysis.sh](../../sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh) (and again by run_discordant-followup.sh).

**Outputs:** `<run>/analysis/test/confidence/` for the held-out test set, `<run>/analysis/<set>/confidence/` for each external set (e.g. `avid`, `oasis`).

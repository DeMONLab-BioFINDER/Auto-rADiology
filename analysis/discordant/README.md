# discordant: the scans where the model and the visual read disagree

There are two kinds of disagreement:

- **Model − / Read +**: readers called the scan positive, the model did not.
- **Model + / Read −**: the model called it positive, readers did not.

These scripts look at what those scans have in common: how much tau they have, where it is, who the people are, and how sure the model was.

Two drivers run them on a finished model:

- [run_visual-read-analysis.sh](../../sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh): the main analysis.
- [run_discordant-followup.sh](../../sbatch_scripts/visual_read/analysis/run_discordant-followup.sh): the follow-up questions. It needs the main analysis first.

| Script | What it answers | Run by |
|---|---|---|
| [list_discordant_cases.py](list_discordant_cases.py) | Which scans are discordant? (A list with IDs; stays on Berzelius.) | main analysis |
| [plot_discordant_findings.py](plot_discordant_findings.py) | The headline figure and table: how the discordant scans differ from the agreeing ones, with effect sizes. | main analysis |
| [plot_discordant_demographics.py](plot_discordant_demographics.py) | Age, sex, diagnosis, APOE and site of the discordant scans. | main analysis |
| [analyze_errors_at_same_suvr.py](analyze_errors_at_same_suvr.py) | At the same amount of tau, are disagreements more common in some groups? | main analysis |
| [analyze_reader_votes.py](analyze_reader_votes.py) | Where readers' individual votes exist: were the discordant scans also the ones readers disagreed on? | main analysis, follow-up, submit_case-viewers.sh |
| [asymmetry_visual_read.py](asymmetry_visual_read.py) | Is the tau more one-sided (left vs right) in discordant scans? (Following Karagianni 2026.) | main analysis; all regions: submit_asymmetry-all-regions.sh |
| [discordant_by_confidence.py](discordant_by_confidence.py) | Were the discordant scans the ones the model was unsure about? | follow-up |
| [regional_suvr_by_group.py](regional_suvr_by_group.py) | Tau (SUVR) per CenTauR region, per group. | follow-up |
| [read_positive_factors_at_same_suvr.py](read_positive_factors_at_same_suvr.py) | At the same amount of tau, what makes readers call a scan positive? | follow-up |
| [amyloid_negative_read_positive.py](amyloid_negative_read_positive.py) | The scans that are read positive but amyloid negative. | follow-up |
| [discordant_summary_table.py](discordant_summary_table.py) | Collects the Model − / Read + results from the scripts above into one table. | follow-up |

**Outputs:** `<run>/analysis/test/discordant/` for the held-out test set, `<run>/analysis/<set>/discordant/` for each external set (e.g. `avid`, `oasis`). `analyze_reader_votes.py` writes to `discordant/reader_votes/` there (out-of-fold votes: `<run>/analysis/oof/discordant/reader_votes/`).

Some outputs list scan IDs. Those stay on Berzelius.

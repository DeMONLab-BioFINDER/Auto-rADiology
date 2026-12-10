"""The Snakemake experiment (workflow/Snakefile) step by step, on fake data in a test project.

Same commands and settings as the rules, with config exclude=OASIS and extra_externals=[AVID_unseen] (the
noOASIS setup of the OHBM abstract). Only the sizes are cut down: a small CNN (FAKE_MODEL) and a few epochs.
Not covered here: occlusion maps and voxelwise statistics (rules in occlusion.smk / statistics.smk).
If you change a rule's command, change the matching step here too.
"""
import json
import re
from pathlib import Path

import pandas as pd

from tests.fake_data import DATA_TYPE
from tests.launch import make_test_project, run_bash, run_python

EXCLUDE = "OASIS"
EXTERNALS = [f"{EXCLUDE}_unseen", "AVID_unseen"]
FAKE_MODEL = json.dumps({"pool": "attention", "widths": [8, 16, 32, 64]})   # the real model, narrower
CV_EPOCHS = 4        # upper limit for each CV fold (early stopping as in the rule)
MIN_FINAL_EPOCHS = 8  # the fake CV's median epoch is tiny; train the final model a bit longer so it learns


def train_args(data):
    """TRAIN_ARGS in training.smk, plus test-only speed settings."""
    return ["--no-tune", "--dataset", "Gothenburg", "--data_type", DATA_TYPE, "--input_path", data,
            "--targets", "visual_read", "--stratifycvby", "site,visual_read", "--train_size", "0.80",
            "--val_size", "0.00", "--test_size", "0.20", "--cls_loss", "softmax", "--exclude_sites", EXCLUDE,
            "--model_kwargs", FAKE_MODEL, "--num_workers", "0", "--batch_size", "4", "--lr", "0.001"]


def split_demographics(data):
    """rule split_demographics: demo.csv -> demo_noOASIS.csv (training pool + test) and demo_OASIS_unseen.csv."""
    demo = pd.read_csv(data / "demo.csv")
    demo = demo.loc[:, ~demo.columns.astype(str).str.startswith("Unnamed")]
    out = demo["site"].astype(str) == EXCLUDE
    demo[~out].to_csv(data / f"demo_no{EXCLUDE}.csv", index=False)
    demo[out].to_csv(data / f"demo_{EXCLUDE}_unseen.csv", index=False)


def run_pipeline(root):
    """Run every step; return a dict with the folders and the analysis driver's output."""
    code, data = make_test_project(root)
    results = Path(root) / "results"
    name = f"{DATA_TYPE}-attention-no{EXCLUDE}"
    cv_run, run = results / f"{name}-cv5", results / f"{name}-final"

    split_demographics(data)

    # rule cv5
    log = run_python(code, "run.py", *train_args(data), "--run_kfold_cv", "--n_splits", "5", "--es_patience", "15",
                     "--es_min_delta", "0.001", "--no-lr_scheduler", "--epochs", CV_EPOCHS, "--run_name", f"{name}-cv5")
    median_epoch = int(re.search(r"Median best_epoch across folds: (\d+)", log).group(1))
    run_python(code, "results_plotting/plot_cv_summary.py", cv_run)

    # rule final_model
    run_python(code, "run.py", *train_args(data), "--epochs", max(median_epoch, MIN_FINAL_EPOCHS),
               "--run_name", f"{name}-final")
    run_python(code, "results_plotting/plot_visual_read_results.py", run, "--dataset", "Gothenburg")

    # rule evaluate_external, for each external set
    for ext in EXTERNALS:
        run_python(code, "run_val.py", "--dataset", ext, "--best_model_folder", run, "--model", "CNN3D",
                   "--data_type", DATA_TYPE, "--input_path", data, "--targets", "visual_read", "--cls_loss", "softmax",
                   "--few_shot", "0", "--model_kwargs", FAKE_MODEL, "--num_workers", "0")
        run_python(code, "results_plotting/plot_visual_read_results.py", run, "--dataset", ext)

    # rule analysis (PKL_DIR: Snakemake relies on the driver's Berzelius default)
    analysis_log = run_bash(code, "sbatch_scripts/run_visual-read-analysis.sh", run,
                            env={"DEMO": str(data / f"demo_no{EXCLUDE}.csv"), "DATA": str(data),
                                 "EXTS": " ".join(EXTERNALS), "PKL_DIR": str(data / "pkl")})
    return {"root": Path(root), "code": code, "data": data, "results": results, "cv_run": cv_run, "run": run,
            "median_epoch": median_epoch, "analysis_log": analysis_log}

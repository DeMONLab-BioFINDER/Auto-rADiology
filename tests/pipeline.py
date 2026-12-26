"""The Snakemake experiment (workflow/Snakefile) step by step, on fake data in a test project.

Same commands and settings as the rules, with config exclude=OASIS and extra_externals=[AVID_unseen] (the
noOASIS setup of the OHBM abstract). Only the sizes are cut down: a small CNN (FAKE_MODEL), a few epochs, few
permutations. After the Snakemake rules, the two follow-up scripts run on the result as well
(run_discordant-followup.sh, submit_case-viewers.sh). Then the regional SUVR model (run_suvr_model).
occlusion_group_maps.py and make_case_viewer.py only accept the real MNI grid, so they get the occlusion maps
pasted into that grid (fake_data.to_mni_grid); everything else runs on the small fake grid.
If you change a rule's command, change the matching step here too.
"""
import json
import re
from pathlib import Path

import pandas as pd

from tests.fake_data import ATLAS_NAME, DATA_TYPE, pkl_to_mni_grid, to_mni_grid
from tests.launch import make_test_project, run_bash, run_python

EXCLUDE = "OASIS"
EXTERNALS = [f"{EXCLUDE}_unseen", "AVID_unseen"]
FAKE_MODEL = json.dumps({"pool": "attention", "widths": [8, 16, 32, 64]})   # the real model, narrower
CV_EPOCHS = 4        # upper limit for each CV fold (early stopping as in the rule)
MIN_FINAL_EPOCHS = 8  # the fake CV's median epoch is tiny; train the final model a bit longer so it learns
OCCLUSION_CHUNKS = 2
SUVR_TARGETS = "MetaTemporal,MesialTemporal,Frontal,TemporoParietal"
N_PERM = 50           # permutations for the voxelwise and occlusion tests (5000 / 10000 for real)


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
    run_python(code, "analysis/performance/plot_cv_summary.py", cv_run)

    # rule final_model
    run_python(code, "run.py", *train_args(data), "--epochs", max(median_epoch, MIN_FINAL_EPOCHS),
               "--run_name", f"{name}-final")
    run_python(code, "analysis/performance/plot_visual_read_results.py", run, "--dataset", "Gothenburg")

    # rule evaluate_external, for each external set
    for ext in EXTERNALS:
        run_python(code, "run_val.py", "--dataset", ext, "--best_model_folder", run, "--model", "CNN3D",
                   "--data_type", DATA_TYPE, "--input_path", data, "--targets", "visual_read", "--cls_loss", "softmax",
                   "--few_shot", "0", "--model_kwargs", FAKE_MODEL, "--num_workers", "0")
        run_python(code, "analysis/performance/plot_visual_read_results.py", run, "--dataset", ext)

    sets = ["test"] + EXTERNALS
    demo_pool, masks, atlas, pkl = data / f"demo_no{EXCLUDE}.csv", data / "masks", data / "atlases" / ATLAS_NAME, data / "pkl"

    # rules occlusion_chunk + occlusion_group_maps, for each set
    for s in sets:
        for chunk in range(OCCLUSION_CHUNKS):
            run_bash(code, "sbatch_scripts/visual_read/occlusion/submit_occlusion-all.sh", run,
                     env={"SLURM_ARRAY_TASK_ID": str(chunk), "SLURM_ARRAY_TASK_COUNT": str(OCCLUSION_CHUNKS),
                          "POOL": "attention", "DATA_TYPE": DATA_TYPE, "DATASET": "Gothenburg" if s == "test" else s,
                          "INPUT_PATH": str(data), "MODEL_KWARGS": FAKE_MODEL})
        occ = occlusion_dir(run, s)
        run_python(code, "analysis/occlusion/merge_occlusion_chunks.py", occ)
        mni = to_mni_grid(occ, occ.with_name(occ.name + "_mni"))   # see the docstring
        occ.rename(occ.with_name(occ.name + "_small"))
        mni.rename(occ)
        run_python(code, "analysis/occlusion/occlusion_group_maps.py", occ, "--centaur_dir", masks, "--atlas_dir", atlas,
                   "--regions", masks / "fda_regions_MNI152NLin2009cAsym.nii.gz", "--label", s, "--n_perm", N_PERM)

    # rule voxelwise_stats, for each set
    for s in sets:
        set_args = ["--set", "test"] if s == "test" else \
            ["--set", "avid", "--ext_dataset", s, "--ext_demo_csv", data / f"demo_{s}.csv"]
        run_python(code, "analysis/voxelwise/voxelwise_stats_visual_read.py", run, *set_args, "--demo_csv", demo_pool,
                   "--pkl_dir", pkl, "--ref_mask", masks / "voi_CerebGry_tau_2mm.nii", "--atlas_dir", atlas,
                   "--n_perm", N_PERM, "--n_jobs", "1", "--out_dir", run / "analysis" / label(s) / "voxelwise" / "voxelwise_stats")

    # rule analysis (PKL_DIR: Snakemake relies on the driver's Berzelius default)
    analysis_log = run_bash(code, "sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh", run,
                            env={"DEMO": str(demo_pool), "DATA": str(data), "EXTS": " ".join(EXTERNALS),
                                 "PKL_DIR": str(pkl)})

    # not in Snakemake: discordant follow-up and the case viewers (AVID as the external set, as on Berzelius)
    followup_log = run_bash(code, "sbatch_scripts/visual_read/analysis/run_discordant-followup.sh", run,
                            env={"DATA": str(data), "EXT": "AVID_unseen", "PKL_DIR": str(pkl)})
    cases = [run / "analysis/test/discordant/discordant_by_confidence/cases.csv",
             run / "analysis/avid/discordant/discordant_by_confidence/cases.csv"]
    pkl_mni = pkl_to_mni_grid(pkl, data / "pkl_mni", pd.concat(pd.read_csv(c) for c in cases)["ID"])
    run_bash(code, "sbatch_scripts/visual_read/analysis/submit_case-viewers.sh", run, env={"DATA": str(data), "PKL_DIR": str(pkl_mni)})

    run_suvr_model(code, data)
    return {"root": Path(root), "code": code, "data": data, "results": results, "cv_run": cv_run, "run": run,
            "median_epoch": median_epoch, "analysis_log": analysis_log, "followup_log": followup_log}


def run_suvr_model(code, data):
    """The regional SUVR regressor: submit_suvr-cv5.sh, submit_suvr-final.sh and submit_suvr-val-AVID.sh, same
    settings (those scripts have the Berzelius data type and folders written in, so their commands are repeated
    here; keep them in step). One difference: stratified by Universal only, not site,Universal (4 sites x 5
    SUVR bins = 20 groups, more than the 16 fake test scans)."""
    suvr = ["--no-tune", "--dataset", "Gothenburg", "--data_type", DATA_TYPE, "--input_path", data,
            "--targets", SUVR_TARGETS, "--stratifycvby", "Universal", "--reg_loss", "mse",
            "--train_size", "0.80", "--val_size", "0.00", "--test_size", "0.20",
            "--model_kwargs", FAKE_MODEL, "--num_workers", "0", "--batch_size", "4", "--lr", "0.001"]
    run_python(code, "run.py", *suvr, "--run_kfold_cv", "--n_splits", "5", "--es_patience", "15", "--es_min_delta",
               "0.001", "--no-lr_scheduler", "--epochs", CV_EPOCHS, "--run_name", "suvr-mse-cv5")
    cv_run, run = Path(data).parent / "results" / "suvr-mse-cv5", Path(data).parent / "results" / "suvr-mse-final"
    run_python(code, "analysis/performance/plot_cv_summary.py", cv_run)
    run_python(code, "run.py", *suvr, "--epochs", MIN_FINAL_EPOCHS, "--run_name", run.name)
    run_python(code, "analysis/suvr_model/plot_heldout_test_results.py", run, "--dataset", "Gothenburg")
    run_python(code, "run_val.py", "--dataset", "AVID_unseen", "--best_model_folder", run, "--model", "CNN3D",
               "--data_type", DATA_TYPE, "--input_path", data, "--targets", SUVR_TARGETS, "--few_shot", "0",
               "--model_kwargs", FAKE_MODEL, "--num_workers", "0")
    run_python(code, "analysis/suvr_model/plot_unseen_validation_results.py", "--final_run_dir",
               run / "validation")   # the folder run_val.py prints as its output directory


def label(s):
    """As in the Snakefile: test, oasis, avid."""
    return s.removesuffix("_unseen").lower()


def occlusion_dir(run, s):
    """As in the Snakefile."""
    tag = "" if s == "test" else f"{s}_"
    return run / "validation" / "visualization" / f"occlusion_all_{tag}logit_median_brain_mask4_ov0.5"

# src/params.py
import os
import argparse
from datetime import datetime

from src.utils import get_device

def parse_arguments():
    # Load essential settings from external file if available
    script_dir, proj_path = get_proj_path()

    parser = argparse.ArgumentParser(description="PET -> visual read (binary) / Centiloid (regression) with Optuna hyperparameter tuning.")

    parser.add_argument("--model", type=str, default="CNN3D", help="Class name in models.py (e.g., CNN3D, UNet3D, ResNet50_3D, DenseNet121_3D...)")
    parser.add_argument('--model_name_extra', type=str, default="", help='Extra name to be used as the result folder name. E.g. parameters or others tests names')
    parser.add_argument('--run_name', type=str, default="",
                        help="Fixed name (or path) for the run folder in <proj_path>/results, e.g. visual_read/snakemake/<name> "
                             "(instead of <visual_read|suvr>/experiments/<data_type>/<tag>_<timestamp>), so a workflow (workflow/Snakefile) knows where the outputs land.")
    parser.add_argument('--exclude_sites', nargs='*', default=[],
                        help="Cohorts (values of the 'site' column) left out of training, validation and test entirely, "
                             "e.g. --exclude_sites OASIS to keep OASIS as an external set (evaluated with run_val.py "
                             "--dataset OASIS_unseen).")
    parser.add_argument('--force_test_ids', nargs='*', default=[], metavar="CSV",
                        help="csv file(s) with an ID column: these people go to the held-out test set after the usual "
                             "split (everyone else stays where they were), e.g. the post-mortem overlap written by "
                             "analysis/dataset/postmortem_overlap.py --write_ids.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the train/test and CV splits (and training, unless --train_seed is set).")
    parser.add_argument("--train_seed", type=int, default=None,
                        help="Seed for weight initialisation, shuffling and augmentation only - the splits stay on --seed. "
                             "Default: same as --seed. Use to retrain a model on the same test set with a different seed.")
    parser.add_argument("--device", type=str, default=get_device(), help='e.g., "cpu", "cuda", "cuda:0"')

    # Input paths and data
    parser.add_argument("--dataset", type=str, default="Gothenburg", help="Dataset name, ADNI, IDEAS, or ADNI_CL (suffix to load demographics .csv)")
    parser.add_argument("--data_type", type=str, default="tau_T1MNI", help="Type of data to process")
    parser.add_argument("--input_path", type=str, default='', help='Data folder: holds <data_type>/ (images or cached tensors) and the demographics csvs. Default <proj_path>/data') # Berkeley server ADNI data path: /home/jagust/xnat/squid/adni/
    parser.add_argument("--data_suffix", type=str, default='', help='images finding pattern **/*<suffix>/*/*/*.nii* for find_pet_images function, specifically to IDEAS data. e.g._Inten_Norm or SCANS (folder name of Berkeley server ADNI data)')
    parser.add_argument("--targets", type=str, default="visual_read", help="Predict variables name, corresponds to column names in demographics.csv, seperate by ,")
    parser.add_argument("--image_shape", nargs=3, type=int, default=[128,128,128], help="Input image shape (x,y,z) after resampling, can be tuned by Optuna")
    parser.add_argument("--input_cl", type=str, default=None, help="Name of extra input CL used to plug in at the last fully connected layer, should be the column name in demo.csv e.g. CL, CL_pred")
    parser.add_argument("--extra_global_feats", type=str, default=None, help="Extra gloabl input used to plug in at the last fully connected layer. e.g. p95,std,frac_hi")
    
    # Model args
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", action=argparse.BooleanOptionalAction, default=True,
                         help="Halve the learning rate when validation loss stalls (ReduceLROnPlateau, patience 3). "
                              "--no-lr_scheduler keeps the learning rate fixed, so a CV fold's best epoch carries over "
                              "to a final model trained without a validation set (which never uses the scheduler).")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--model_kwargs", type=str, default="", help='JSON string of extra kwargs for the selected model (e.g., \'{"features": 32}\')')
    
    # Training
    parser.add_argument("--epochs", type=int, default=200) # true model should start with 30 
    parser.add_argument("--loss_weight_cls", type=float, default=1.0, help="Weight applied to the classification loss (visual_read) in the combined multi-task loss.")
    parser.add_argument("--loss_weight_reg", type=float, default=1.0, help="Weight applied to the regression loss (regional SUVR targets) in the combined multi-task loss.")
    parser.add_argument("--cls_loss", type=str, default="softmax", choices=["bce", "softmax"],
                         help="Binary visual_read classification head: single-logit BCEWithLogitsLoss ('bce') or "
                              "2-logit softmax+CrossEntropyLoss ('softmax'). CV shows 'softmax' converges to the "
                              "same AUC/accuracy but with far more consistent early-stopping epochs across folds. "
                              "Ignored (always softmax/CrossEntropyLoss) when visual_read has >2 classes.")
    parser.add_argument("--class_weight_cls", action=argparse.BooleanOptionalAction, default=False,
                         help="Weight the visual_read classification loss inversely by class frequency in the training fold, to counteract class imbalance (rare class contributes more per-sample loss). Off by default.")
    parser.add_argument("--balance_sampling_by", type=str, default="",
                         help="Column name to inverse-frequency balance the TRAINING sampler by (WeightedRandomSampler, "
                              "with replacement); e.g. 'site' to balance across cohorts, or 'visual_read' to oversample "
                              "the minority class as an alternative to --class_weight_cls's loss-level reweighting. "
                              "Empty (default) = off, plain shuffling. Only affects the train split, not val/test. "
                              "Not intended to be combined with --class_weight_cls or another --balance_sampling_by "
                              "column in the same run - keep imbalance-handling experiments isolated to one variable "
                              "at a time. No-ops with a warning if the named column isn't in the data.")
    parser.add_argument("--decision_threshold", type=float, default=0.5,
                         help="Probability cutoff for visual_read predictions (prob > threshold -> positive). Kept at 0.5: on CV out-of-fold predictions 0.5 already gives ~98%% specificity (archive/results_plotting/compare_thresholds_visual_read.py).")
    parser.add_argument("--reg_loss", type=str, default='smoothl1', choices=["mse","smoothl1"], help="regression loss name")
    parser.add_argument("--smoothl1_beta", type=float, default=0.2, help="Regression SmoothL1 beta in target units.")
    parser.add_argument("--num_workers", type=int, default=8) # 8 on the cluster, 2 on mac
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to load (optional)")
    parser.add_argument("--amp", type=bool, default=True, help="Use automatic mixed precision if CUDA is available.")
    parser.add_argument("--train_repeat", type=int, default=1, help="Repeat each training sample this many times for augmentation.")
    parser.add_argument("--rot_aug_deg", nargs=3, type=float, default=None, metavar=("PITCH", "ROLL", "YAW"),
                        help="Random rotation augmentation on the training loader only: up to +/- this many degrees "
                             "about each axis (pitch = nodding forward/back, roll = ear to shoulder, yaw = turning), "
                             "about the centre of the box. Off by default. For cubic-voxel inputs (2 mm, MNI). "
                             "e.g. --rot_aug_deg 15 3 3 for the head tilt measured in the 2 mm scans (archive/scripts/check_t1_rotation.py).")
    parser.add_argument("--es_patience", "--patience", dest="es_patience", type=int, default=10, help="Early stopping patience in epochs.")
    parser.add_argument("--es_min_delta", "--min_delta", dest="es_min_delta", type=float, default=0.001, help="Minimum validation-loss improvement required to reset early stopping.")
    parser.add_argument("--run_kfold_cv", action=argparse.BooleanOptionalAction, default=False, help="Run k-fold CV on the training pool.")

    # CV
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds for StratifiedKFold.")
    parser.add_argument("--stratifycvby", default="site,visual_read", help=",site,tracer, List of column names to stratify by (e.g., visual_read CL age gender).")
    parser.add_argument("--samesubject_col", type=str, default=None, help="Column name to identify same subjects to keep them in the same split (e.g., sameID).")
    parser.add_argument("--train_size", type=float, default=0.64, help="Training fraction for direct hold-out runs.")
    parser.add_argument("--val_size", type=float, default=0.16, help="Validation fraction for direct hold-out runs. Set to 0 for pure train/test runs.")
    parser.add_argument("--test_size", type=float, default=0.20, help="Testing fraction for direct hold-out runs.")
    
    # Hypertune - Optuna
    parser.add_argument("--tune", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n_trials", type=int, default=60) #60
    parser.add_argument("--proxy_epochs", type=int, default=60, help="Epochs per trial (proxy).")
    parser.add_argument("--proxy_folds", type=int, default=5, help="Folds per trial (proxy).") #5
    parser.add_argument("--study_name", type=str, default="optuna")
    parser.add_argument("--storage", type=str, default="", help='Optuna storage, e.g. "sqlite:///optuna.db"')
    parser.add_argument("--tune_timeout", type=int, default=None, help="Seconds to stop tuning (optional).")
    
    # Validation / Testing
    parser.add_argument("--best_model_folder", type=str, default=None, help="Path to the folder that contains the best model checkpoint for external validation.") #CNN3D_CL_2split80-20_stratify-visual_read,site_IDEAS_Inten_Norm_20251004_022211
    parser.add_argument("--voxel_sizes", type=lambda s: tuple(float(x) for x in s.split(",")), default=None, help="input image voxel sizes in mm as comma-separated values for smoothing, e.g. 2.0,2.0,2.0")
    parser.add_argument("--finetune_epochs", type=int, default=50, help="Max epochs for few-shot finetuning (early stopping usually triggers earlier).")
    parser.add_argument("--few_shot", type=int, default=0, help="Number of few-shot samples to use for fine-tuning.")
    parser.add_argument("--few_shot_iterations", type=int, default=100, help="Number of few-shot iterations to run.")
    parser.add_argument("--unfreeze_layers", type=int, default=1, help="Number of last layers to unfreeze during few-shot finetuning. (e.g., 1 = final linear layer; 2 = dropout + linear).")

    # Visualization
    parser.add_argument("--visualization_name", type=str, default='gradcam', help="Interpretation method: 'gradcam', 'occlusion' or 'attention' (attention-pooling weights; model needs pool=attention)")
    parser.add_argument("--vis_img_list", type=str, default='0,1,2', help="visulize specific subject, ID seperate by comma")
    parser.add_argument("--vis_mask_size", type=int, default=8,
                        help="Occlusion: cube side length in voxels of the occluded patch (on the 128^3 model input). "
                             "Larger = far fewer passes but coarser maps (e.g. 16).")
    parser.add_argument("--vis_overlap", type=float, default=0.75,
                        help="Occlusion: fractional overlap between neighbouring patches (stride = mask_size * (1 - overlap)). "
                             "Lower = fewer passes (e.g. 0.5).")
    parser.add_argument("--vis_n_batch", type=int, default=16, help="Occlusion: occluded volumes per forward batch.")
    parser.add_argument("--vis_occlusion_mode", type=str, default="median_brain",
                        help="Occlusion fill: 'median_brain' (default: this scan's median inside the head, i.e. ordinary "
                             "uptake instead of an artificial dark hole), 'gaussian' (MONAI's default, soft Gaussian dimming "
                             "of the patch; used for maps made before 2026-11-11), 'mean_img', 'mean_patch', or a constant "
                             "such as 0 to blank the patch to zero.")
    parser.add_argument("--vis_occlusion_target", type=str, default="prob", choices=["prob", "logit"],
                        help="Occlusion: what the map measures. 'prob' = drop in class probability; 'logit' = drop in "
                             "the model's log-odds (logit of positive minus logit of negative), which does not get stuck "
                             "when the probability is ~1 or ~0, so very confident scans still get a map.")
    parser.add_argument("--vis_color_max", type=float, default=None,
                        help="Fixed top of the colour scale of the MIP pngs (e.g. 0.3 = a 0.3 drop in probability), so "
                             "colours are comparable between scans. Default: each picture scaled to its own strongest "
                             "value. Each run's summary.csv lists every map's min/max to help pick it.")
    parser.add_argument("--vis_brain_bbox", action="store_true",
                        help="Occlusion: only occlude inside the bounding box of the (non-zero) brain, skipping empty "
                             "background. Output outside the box is 0.")
    parser.add_argument("--vis_out_name", type=str, default=None,
                        help="Folder name under <best_model_folder>/visualization for the maps (default: the "
                             "visualization name, e.g. 'occlusion'). Give each job its own name so jobs running at "
                             "the same time don't write into the same folder.")
    parser.add_argument("--vis_benchmark", action="store_true",
                        help="Do not run the visualization: time a few batches of forward passes on the first selected "
                             "subject and print projected whole-volume occlusion times for several mask/overlap settings.")

    # Parse arguments and set up the output directory
    args, unknown = parser.parse_known_args()
    args = make_output_dir(args, proj_path, script_dir)

    return args


def get_proj_path():
    """
    Dynamically determine the project path based on the current script's location.
    
    Returns:
        list: A list containing the script directory and the project path.
    """
    # Print a message indicating that the project path is being set up
    print("Setting project path based on the current script directory")
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    script_dir = os.path.abspath(os.path.join(current_file_dir, os.pardir))

    # Set the project path to the grandparent folder (uncomment if needed)
    proj_path = os.path.abspath(os.path.join(script_dir, os.pardir)) # set to grandparent folder
    print("Project path set to:", proj_path)
    return [script_dir, proj_path]


def make_output_dir(args, proj_path, script_path):
    """
    Create the output directory based on model arguments.

    Args:
        args (Namespace): Parsed arguments.
        proj_path (str): Project path.

    Returns:
        Namespace: Updated arguments with output path.
    """
    # Generate output date and time
    args.output_date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("Program starts at {}".format(datetime.strptime( args.output_date_time, "%Y%m%d_%H%M%S").strftime("%d-%m-%Y %H:%M:%S")))

    # Define paths
    args.proj_path = proj_path
    args.script_path = script_path
    if not args.input_path: args.input_path = os.path.join(proj_path, "data") # set input path to <proj_path>/data is not stated

    # Construct validation path
    if args.best_model_folder:
        if not os.path.isabs(args.best_model_folder):
            args.best_model_folder = os.path.join(args.proj_path, "results", args.best_model_folder)
        args.output_path = os.path.join(args.best_model_folder, 'validation')
    else:
        # Construct output path'
        if args.tune:
            tune = f'hypertune-optuna-{args.n_trials}trials'
        else:
            tune = format_split_tag(args.train_size, args.val_size, args.test_size)
        args.output_name = args.run_name or default_run_name(args, tune)
        args.output_path = os.path.join(proj_path, "results", args.output_name)

    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)
    print(f"Output directory created at: {args.output_path}")

    return args


def default_run_name(args, tune: str) -> str:
    """Run folder under <proj_path>/results when --run_name isn't given:
    <visual_read|suvr>/experiments/<data_type>/<tag>_<date>_<time>, e.g.
    visual_read/experiments/tau_T1MNI_pts/final-17-attention_20261104_160037.
    tag = --model_name_extra (without a leading 'visual-read-'), else the split / tuning tag; plus the dataset if it
    isn't Gothenburg and the extra last-layer input if any. The full settings are in the run's RUN_INFO.txt."""
    task = "visual_read" if "visual_read" in args.targets.split(",") else "suvr"
    extra = args.model_name_extra
    for prefix in ("visual-read-", "visual_read_"):
        if extra.startswith(prefix):
            extra = extra[len(prefix):]
    parts = [extra or tune]
    if args.tune and extra:
        parts.append(tune)
    if args.dataset != "Gothenburg":
        parts.append(args.dataset)
    if args.input_cl:
        parts.append(f"input-{args.input_cl}")
    return f"{task}/experiments/{args.data_type}/{'-'.join(parts)}_{args.output_date_time}"


def format_split_tag(train_size: float, val_size: float, test_size: float) -> str:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train_size + val_size + test_size must sum to 1.0, got {total:.6f}")

    to_pct = lambda x: int(round(x * 100))
    if val_size <= 0:
        return f"2split{to_pct(train_size)}-{to_pct(test_size)}"
    return f"3split{to_pct(train_size)}-{to_pct(val_size)}-{to_pct(test_size)}"
